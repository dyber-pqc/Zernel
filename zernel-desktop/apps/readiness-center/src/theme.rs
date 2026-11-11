// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! How the Readiness Center looks.
//!
//! The values are the "datacenter" tokens of the design kit
//! (design/tokens.json, mockups/Server.html): a light, dense console with
//! a header strip, a navigation pane and bordered white panels. Colours
//! carry meaning only together with a text label, never alone.

use egui::{Color32, FontData, FontDefinitions, FontFamily, FontId, Pos2, Rect, Rounding, Stroke};
use zernel_pqcd::model::Status;

pub const fn rgb(hex: u32) -> Color32 {
    Color32::from_rgb((hex >> 16) as u8, (hex >> 8) as u8, hex as u8)
}

// Surfaces.
pub const CONTENT_BG: Color32 = rgb(0xf3f6f9);
pub const SURFACE: Color32 = Color32::WHITE;
pub const BORDER: Color32 = rgb(0xb9c9d6);
pub const ROW_LINE: Color32 = rgb(0xedf2f6);
pub const ROW_HOVER: Color32 = rgb(0xeaf3fa);
pub const ROW_SELECTED: Color32 = rgb(0xd4e8f7);
pub const TABLE_HEAD: Gradient = &[(0.0, rgb(0xf7fafc)), (1.0, rgb(0xe7eef4))];

// Text.
pub const TEXT: Color32 = rgb(0x12212e);
pub const TEXT_MUTED: Color32 = rgb(0x3f5566);
pub const HEADING: Color32 = rgb(0x24394a);
pub const LINK: Color32 = rgb(0x0b63a8);
pub const NAV_TEXT: Color32 = rgb(0x0b4a78);
pub const NAV_SELECTED_TEXT: Color32 = rgb(0x0b2c45);
pub const ON_DARK: Color32 = Color32::WHITE;
pub const ON_DARK_MUTED: Color32 = rgb(0xc7d6e4);

/// A vertical gradient: positions from 0 (top) to 1 (bottom), in order.
pub type Gradient = &'static [(f32, Color32)];

pub const HEADER_STRIP: Gradient = &[(0.0, Color32::WHITE), (1.0, rgb(0xe7eef4))];
pub const NAV_PANE: Gradient = &[(0.0, rgb(0xe8eef3)), (1.0, rgb(0xd3dee7))];
pub const NAV_SELECTED: Gradient = &[(0.0, Color32::WHITE), (1.0, rgb(0xe2ebf2))];
pub const NAV_SELECTED_BORDER: Color32 = rgb(0x9fb6c8);
pub const WELCOME_BLOCK: Gradient = &[(0.0, rgb(0x2e4a66)), (1.0, rgb(0x1b2f45))];
pub const PANEL_SOFT: Gradient = &[(0.0, Color32::WHITE), (1.0, rgb(0xf2f6f9))];

pub const BUTTON: Gradient = &[(0.0, Color32::WHITE), (1.0, rgb(0xe7eef4))];
pub const BUTTON_HOVER: Gradient = &[(0.0, Color32::WHITE), (1.0, rgb(0xd9e6f0))];
pub const BUTTON_DOWN: Gradient = &[(0.0, rgb(0xd9e6f0)), (1.0, rgb(0xe7eef4))];
pub const PRIMARY: Gradient = &[
    (0.0, rgb(0x6cc4f5)),
    (0.5, rgb(0x2a8fd6)),
    (1.0, rgb(0x1a74b8)),
];
pub const PRIMARY_HOVER: Gradient = &[
    (0.0, rgb(0x82cff8)),
    (0.5, rgb(0x379be0)),
    (1.0, rgb(0x1f7fc6)),
];
pub const PRIMARY_DOWN: Gradient = &[(0.0, rgb(0x1a74b8)), (1.0, rgb(0x2a8fd6))];
pub const PRIMARY_BORDER: Color32 = rgb(0x0b5b96);

pub const NOTICE: Gradient = &[(0.0, rgb(0xfff8e8)), (1.0, rgb(0xffeccc))];
pub const NOTICE_BORDER: Color32 = rgb(0xe8c27a);
pub const NOTICE_TEXT: Color32 = rgb(0x3d2600);
pub const ERROR: Gradient = &[(0.0, rgb(0xfff1ed)), (1.0, rgb(0xfde3dc))];
pub const ERROR_BORDER: Color32 = rgb(0xe3a394);
pub const ERROR_TEXT: Color32 = rgb(0x6e1d0b);
pub const GOOD: Gradient = &[(0.0, rgb(0xf1fbf7)), (1.0, rgb(0xdff5ee))];
pub const GOOD_BORDER: Color32 = rgb(0x9fd6c5);
pub const GOOD_TEXT: Color32 = rgb(0x0b4a3d);

pub const BAR_TRACK: Color32 = rgb(0xdde7ee);
pub const BAR_FILL: Color32 = rgb(0x2a8fd6);
pub const WARN: Color32 = rgb(0xd9860b);

// Sizes, from the kit's type scale and radii.
pub const META: f32 = 12.0;
pub const UI: f32 = 13.0;
pub const BODY: f32 = 14.0;
pub const SECTION: f32 = 16.0;
pub const TITLE: f32 = 20.0;
pub const RADIUS_BUTTON: f32 = 5.0;
pub const RADIUS_CARD: f32 = 8.0;
pub const RADIUS_CHIP: f32 = 9.0;

pub const HEADER_HEIGHT: f32 = 50.0;
pub const NAV_WIDTH: f32 = 230.0;

/// The tint and text colour of a status, for labels.
pub fn status_tint(status: Status) -> (Color32, Color32) {
    match status {
        Status::Pqc => (rgb(0xdff5ee), rgb(0x0b4a3d)),
        Status::Hybrid => (rgb(0xe3eefa), rgb(0x0b3a66)),
        Status::Vulnerable => (rgb(0xfff0cc), rgb(0x6b4810)),
        Status::Weak => (rgb(0xfde3dc), rgb(0x8f2a12)),
        Status::Unknown => (rgb(0xe9eef2), rgb(0x3f5566)),
    }
}

/// The header of a tile whose worst finding has this status. White text
/// has a contrast of at least 4.5 to 1 on each.
pub fn status_header(status: Status) -> Gradient {
    const PQC: Gradient = &[(0.0, rgb(0x1f7e6e)), (1.0, rgb(0x1a6f61))];
    const HYBRID: Gradient = &[(0.0, rgb(0x2478b0)), (1.0, rgb(0x1a5f90))];
    const VULNERABLE: Gradient = &[(0.0, rgb(0xa8660a)), (1.0, rgb(0x8a5207))];
    const WEAK: Gradient = &[(0.0, rgb(0xb5402a)), (1.0, rgb(0x8f2a12))];
    const UNKNOWN: Gradient = &[(0.0, rgb(0x5d7285)), (1.0, rgb(0x46586a))];
    match status {
        Status::Pqc => PQC,
        Status::Hybrid => HYBRID,
        Status::Vulnerable => VULNERABLE,
        Status::Weak => WEAK,
        Status::Unknown => UNKNOWN,
    }
}

pub fn regular(size: f32) -> FontId {
    FontId::new(size, FontFamily::Proportional)
}

pub fn semibold(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("semibold".into()))
}

pub fn bold(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("bold".into()))
}

pub fn light(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("light".into()))
}

pub fn mono(size: f32) -> FontId {
    FontId::new(size, FontFamily::Monospace)
}

/// The fonts of the system, read from where their packages put them. A
/// font that is not installed falls back to the toolkit's own.
const FONT_FILES: &[(&str, &[&str])] = &[
    ("selawik", &["/usr/share/fonts/truetype/selawik/selawk.ttf"]),
    (
        "selawik-semibold",
        &["/usr/share/fonts/truetype/selawik/selawksb.ttf"],
    ),
    (
        "selawik-bold",
        &["/usr/share/fonts/truetype/selawik/selawkb.ttf"],
    ),
    (
        "selawik-light",
        &["/usr/share/fonts/truetype/selawik/selawkl.ttf"],
    ),
    (
        "b612-mono",
        &[
            "/usr/share/fonts/opentype/b612/B612Mono-Regular.otf",
            "/usr/share/fonts/truetype/b612/B612Mono-Regular.ttf",
        ],
    ),
];

fn fonts() -> FontDefinitions {
    let mut fonts = FontDefinitions::default();
    let mut loaded = Vec::new();
    for (name, paths) in FONT_FILES {
        if let Some(bytes) = paths.iter().find_map(|path| std::fs::read(path).ok()) {
            fonts
                .font_data
                .insert((*name).to_string(), FontData::from_owned(bytes));
            loaded.push(*name);
        }
    }
    let has = |name: &str| loaded.contains(&name);
    // The toolkit's own fonts stay behind ours, for signs ours lack.
    let fallback = fonts
        .families
        .get(&FontFamily::Proportional)
        .cloned()
        .unwrap_or_default();
    let family = |first: &str| -> Vec<String> {
        let mut list = Vec::new();
        if has(first) {
            list.push(first.to_string());
        }
        if has("selawik") && first != "selawik" {
            list.push("selawik".to_string());
        }
        list.extend(fallback.iter().cloned());
        list
    };
    fonts
        .families
        .insert(FontFamily::Proportional, family("selawik"));
    fonts.families.insert(
        FontFamily::Name("semibold".into()),
        family("selawik-semibold"),
    );
    fonts
        .families
        .insert(FontFamily::Name("bold".into()), family("selawik-bold"));
    fonts
        .families
        .insert(FontFamily::Name("light".into()), family("selawik-light"));
    if has("b612-mono") {
        fonts
            .families
            .entry(FontFamily::Monospace)
            .or_default()
            .insert(0, "b612-mono".to_string());
    }
    fonts
}

/// Give the toolkit our fonts, colours and spacing. Called once.
pub fn install(ctx: &egui::Context) {
    ctx.set_fonts(fonts());

    let mut style = (*ctx.style()).clone();
    style.visuals = egui::Visuals::light();
    let visuals = &mut style.visuals;
    visuals.override_text_color = Some(TEXT);
    visuals.panel_fill = CONTENT_BG;
    visuals.window_fill = SURFACE;
    visuals.window_stroke = Stroke::new(1.0_f32, BORDER);
    visuals.window_rounding = Rounding::same(RADIUS_CARD);
    visuals.menu_rounding = Rounding::same(RADIUS_BUTTON);
    visuals.extreme_bg_color = SURFACE;
    visuals.faint_bg_color = rgb(0xf8fafc);
    visuals.hyperlink_color = LINK;
    visuals.selection.bg_fill = ROW_SELECTED;
    visuals.selection.stroke = Stroke::new(1.0_f32, NAV_SELECTED_TEXT);
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT);
    for (widget, fill) in [
        (&mut visuals.widgets.inactive, rgb(0xf2f6f9)),
        (&mut visuals.widgets.hovered, rgb(0xe4eef6)),
        (&mut visuals.widgets.active, rgb(0xd4e4f0)),
        (&mut visuals.widgets.open, rgb(0xe4eef6)),
    ] {
        widget.bg_fill = fill;
        widget.weak_bg_fill = fill;
        widget.bg_stroke = Stroke::new(1.0_f32, BORDER);
        widget.fg_stroke = Stroke::new(1.0_f32, TEXT);
        widget.rounding = Rounding::same(RADIUS_BUTTON);
        widget.expansion = 0.0;
    }
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, NAV_SELECTED_BORDER);
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, PRIMARY_BORDER);

    style.spacing.item_spacing = egui::vec2(8.0, 6.0);
    style.spacing.button_padding = egui::vec2(12.0, 5.0);
    style.spacing.interact_size.y = 26.0;
    style.spacing.menu_margin = egui::Margin::same(6.0);
    style.spacing.scroll.bar_width = 10.0;
    style.spacing.scroll.floating = false;

    use egui::TextStyle;
    style.text_styles = [
        (TextStyle::Small, regular(META)),
        (TextStyle::Body, regular(BODY)),
        (TextStyle::Button, regular(UI)),
        (TextStyle::Heading, semibold(TITLE)),
        (TextStyle::Monospace, mono(UI)),
    ]
    .into();
    ctx.set_style(style);
}

/// The outline of a rectangle with rounded corners, clockwise from the
/// top left, with an extra point on each side at every height in
/// `breaks`, so that a gradient can change direction there.
fn outline(rect: Rect, rounding: Rounding, breaks: &[f32]) -> Vec<Pos2> {
    const STEPS: usize = 6;
    let limit = 0.5 * rect.width().min(rect.height());
    let mut points = Vec::new();
    let corner = |centre: Pos2, radius: f32, start: f32, points: &mut Vec<Pos2>| {
        if radius < 0.5 {
            points.push(centre);
            return;
        }
        for step in 0..=STEPS {
            let angle = start + std::f32::consts::FRAC_PI_2 * step as f32 / STEPS as f32;
            points.push(centre + radius * egui::vec2(angle.cos(), angle.sin()));
        }
    };
    let (nw, ne, se, sw) = (
        rounding.nw.min(limit),
        rounding.ne.min(limit),
        rounding.se.min(limit),
        rounding.sw.min(limit),
    );
    let pi = std::f32::consts::PI;
    corner(rect.left_top() + egui::vec2(nw, nw), nw, pi, &mut points);
    corner(
        rect.right_top() + egui::vec2(-ne, ne),
        ne,
        1.5 * pi,
        &mut points,
    );
    for y in breaks
        .iter()
        .filter(|y| **y > rect.top() + ne && **y < rect.bottom() - se)
    {
        points.push(Pos2::new(rect.right(), *y));
    }
    corner(
        rect.right_bottom() + egui::vec2(-se, -se),
        se,
        0.0,
        &mut points,
    );
    corner(
        rect.left_bottom() + egui::vec2(sw, -sw),
        sw,
        0.5 * pi,
        &mut points,
    );
    for y in breaks
        .iter()
        .rev()
        .filter(|y| **y > rect.top() + nw && **y < rect.bottom() - sw)
    {
        points.push(Pos2::new(rect.left(), *y));
    }
    points
}

fn mix(a: Color32, b: Color32, t: f32) -> Color32 {
    let channel = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t).round() as u8;
    Color32::from_rgb(
        channel(a.r(), b.r()),
        channel(a.g(), b.g()),
        channel(a.b(), b.b()),
    )
}

fn colour_at(stops: Gradient, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    for pair in stops.windows(2) {
        let ((from, a), (to, b)) = (pair[0], pair[1]);
        if t <= to {
            return mix(
                a,
                b,
                if to > from {
                    (t - from) / (to - from)
                } else {
                    0.0
                },
            );
        }
    }
    stops
        .last()
        .map(|stop| stop.1)
        .unwrap_or(Color32::TRANSPARENT)
}

/// Fill a rounded rectangle with a vertical gradient.
///
/// The toolkit only fills with one colour, so this builds the shape as
/// triangles around a point in the middle and colours each corner of
/// each triangle by its height. Draw a border over the edge afterwards:
/// it is not smoothed.
pub fn gradient_shape(rect: Rect, rounding: Rounding, stops: Gradient) -> egui::Shape {
    if rect.width() < 1.0 || rect.height() < 1.0 || stops.is_empty() {
        return egui::Shape::Noop;
    }
    let height_at = |t: f32| rect.top() + t * rect.height();
    // Every inner stop needs a row of corners, the middle one included.
    let breaks: Vec<f32> = stops[1..stops.len().saturating_sub(1)]
        .iter()
        .map(|stop| height_at(stop.0))
        .collect();
    let colour = |point: Pos2| colour_at(stops, (point.y - rect.top()) / rect.height());
    let mut mesh = egui::Mesh::default();
    // One strip per band keeps every triangle inside one pair of stops.
    let mut bands = vec![rect.top()];
    bands.extend(breaks.iter().copied());
    bands.push(rect.bottom());
    let points = outline(rect, rounding, &breaks);
    for band in bands.windows(2) {
        let (top, bottom) = (band[0], band[1]);
        let inside: Vec<Pos2> = points
            .iter()
            .copied()
            .filter(|p| p.y >= top - 0.01 && p.y <= bottom + 0.01)
            .collect();
        if inside.len() < 3 {
            continue;
        }
        let centre = Pos2::new(rect.center().x, 0.5 * (top + bottom));
        let base = mesh.vertices.len() as u32;
        mesh.colored_vertex(centre, colour(centre));
        for point in &inside {
            mesh.colored_vertex(*point, colour(*point));
        }
        let count = inside.len() as u32;
        for i in 0..count {
            mesh.add_triangle(base, base + 1 + i, base + 1 + (i + 1) % count);
        }
    }
    egui::Shape::mesh(mesh)
}

pub fn fill_gradient(painter: &egui::Painter, rect: Rect, rounding: Rounding, stops: Gradient) {
    painter.add(gradient_shape(rect, rounding, stops));
}

/// A gradient panel with a border: the building block of the console.
pub fn panel(
    painter: &egui::Painter,
    rect: Rect,
    rounding: Rounding,
    stops: Gradient,
    border: Color32,
) {
    fill_gradient(painter, rect, rounding, stops);
    painter.rect_stroke(rect, rounding, Stroke::new(1.0_f32, border));
}

/// A plain panel with a border.
pub fn flat_panel(
    painter: &egui::Painter,
    rect: Rect,
    rounding: Rounding,
    fill: Color32,
    border: Color32,
) {
    painter.rect(rect, rounding, fill, Stroke::new(1.0_f32, border));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn contrast(a: Color32, b: Color32) -> f32 {
        let luminance = |c: Color32| {
            let channel = |v: u8| {
                let v = v as f32 / 255.0;
                if v <= 0.03928 {
                    v / 12.92
                } else {
                    ((v + 0.055) / 1.055).powf(2.4)
                }
            };
            0.2126 * channel(c.r()) + 0.7152 * channel(c.g()) + 0.0722 * channel(c.b())
        };
        let (la, lb) = (luminance(a), luminance(b));
        (la.max(lb) + 0.05) / (la.min(lb) + 0.05)
    }

    const ALL: [Status; 5] = [
        Status::Weak,
        Status::Vulnerable,
        Status::Unknown,
        Status::Hybrid,
        Status::Pqc,
    ];

    /// The kit asks for 4.5 to 1 on the actual background.
    #[test]
    fn text_is_readable_on_every_surface_it_is_put_on() {
        for status in ALL {
            let (tint, text) = status_tint(status);
            assert!(
                contrast(tint, text) >= 4.5,
                "{status:?} label: {}",
                contrast(tint, text)
            );
            for (_, stop) in status_header(status) {
                assert!(
                    contrast(*stop, ON_DARK) >= 4.5,
                    "{status:?} header: {}",
                    contrast(*stop, ON_DARK)
                );
            }
        }
        for (surface, text) in [
            (CONTENT_BG, TEXT),
            (CONTENT_BG, TEXT_MUTED),
            (SURFACE, LINK),
            (rgb(0xd3dee7), NAV_TEXT),
            (rgb(0xffeccc), NOTICE_TEXT),
            (rgb(0xfde3dc), ERROR_TEXT),
            (rgb(0xdff5ee), GOOD_TEXT),
            (rgb(0x2e4a66), ON_DARK_MUTED),
            (ROW_SELECTED, TEXT),
        ] {
            assert!(
                contrast(surface, text) >= 4.5,
                "{surface:?} {text:?}: {}",
                contrast(surface, text)
            );
        }
        // The primary button's label is white on its darker two thirds.
        assert!(contrast(rgb(0x1a74b8), ON_DARK) >= 4.5);
    }

    #[test]
    fn a_gradient_is_read_between_its_stops() {
        assert_eq!(colour_at(PRIMARY, 0.0), rgb(0x6cc4f5));
        assert_eq!(colour_at(PRIMARY, 0.5), rgb(0x2a8fd6));
        assert_eq!(colour_at(PRIMARY, 1.0), rgb(0x1a74b8));
        assert_eq!(colour_at(BUTTON, 2.0), rgb(0xe7eef4));
        let middle = colour_at(&[(0.0, Color32::BLACK), (1.0, Color32::WHITE)], 0.5);
        assert!((middle.r() as i32 - 128).abs() <= 1);
    }

    #[test]
    fn an_outline_has_a_point_at_every_break() {
        let rect = Rect::from_min_size(Pos2::ZERO, egui::vec2(100.0, 40.0));
        let square = outline(rect, Rounding::ZERO, &[]);
        assert_eq!(square.len(), 4);
        let round = outline(rect, Rounding::same(5.0), &[20.0]);
        assert_eq!(
            round.iter().filter(|p| (p.y - 20.0).abs() < 0.01).count(),
            2
        );
        assert!(round.iter().all(|p| rect.expand(0.01).contains(*p)));
    }
}
