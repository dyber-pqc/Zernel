// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! The console's own controls: buttons, status labels, navigation rows,
//! panels and the two small pictures it uses. Each is drawn here once so
//! that every page looks the same.

use crate::theme::{self, Gradient};
use egui::{
    Color32, FontId, InnerResponse, Margin, Pos2, Rect, Response, Rounding, Sense, Shape, Stroke,
    Ui,
};
use zernel_pqcd::model::Status;

/// Lay out `add` and draw a gradient panel behind it, whatever size it
/// turns out to have.
pub fn gradient_frame<R>(
    ui: &mut Ui,
    stops: Gradient,
    border: Option<Color32>,
    rounding: Rounding,
    margin: Margin,
    add: impl FnOnce(&mut Ui) -> R,
) -> InnerResponse<R> {
    let background = ui.painter().add(Shape::Noop);
    let inner = egui::Frame::none().inner_margin(margin).show(ui, add);
    let rect = inner.response.rect;
    let mut shapes = vec![theme::gradient_shape(rect, rounding, stops)];
    if let Some(border) = border {
        shapes.push(Shape::rect_stroke(
            rect,
            rounding,
            Stroke::new(1.0_f32, border),
        ));
    }
    ui.painter().set(background, Shape::Vec(shapes));
    inner
}

/// A white panel with a border.
pub fn card<R>(ui: &mut Ui, margin: Margin, add: impl FnOnce(&mut Ui) -> R) -> InnerResponse<R> {
    egui::Frame::none()
        .fill(theme::SURFACE)
        .stroke(Stroke::new(1.0_f32, theme::BORDER))
        .rounding(Rounding::same(theme::RADIUS_CARD))
        .inner_margin(margin)
        .show(ui, add)
}

fn text(ui: &mut Ui, words: &str, font: FontId, colour: Color32) -> Response {
    ui.add(egui::Label::new(
        egui::RichText::new(words).font(font).color(colour),
    ))
}

pub fn label(ui: &mut Ui, words: &str) -> Response {
    text(ui, words, theme::regular(theme::BODY), theme::TEXT)
}

pub fn strong(ui: &mut Ui, words: &str) -> Response {
    text(ui, words, theme::semibold(theme::BODY), theme::TEXT)
}

pub fn muted(ui: &mut Ui, words: &str) -> Response {
    text(ui, words, theme::regular(theme::UI), theme::TEXT_MUTED)
}

pub fn small(ui: &mut Ui, words: &str) -> Response {
    text(ui, words, theme::regular(theme::META), theme::TEXT_MUTED)
}

pub fn code(ui: &mut Ui, words: &str) -> Response {
    text(ui, words, theme::mono(theme::META), theme::TEXT)
}

/// The heading of a section of a page.
pub fn section(ui: &mut Ui, words: &str) -> Response {
    text(ui, words, theme::semibold(theme::SECTION), theme::HEADING)
}

/// A small heading in capitals, as over a group of values.
pub fn caption(ui: &mut Ui, words: &str, colour: Color32) -> Response {
    text(ui, &words.to_uppercase(), theme::bold(theme::META), colour)
}

fn gradient_button(ui: &mut Ui, words: &str, primary: bool, enabled: bool) -> Response {
    let (font, colour) = if primary {
        (theme::semibold(theme::UI), theme::ON_DARK)
    } else {
        (theme::regular(theme::UI), theme::TEXT)
    };
    let galley = ui.painter().layout_no_wrap(words.to_owned(), font, colour);
    let size = egui::vec2(galley.size().x + 28.0, 32.0);
    let (rect, response) = ui.allocate_exact_size(
        size,
        if enabled {
            Sense::click()
        } else {
            Sense::hover()
        },
    );
    response.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, enabled, words));
    if ui.is_rect_visible(rect) {
        let down = enabled && response.is_pointer_button_down_on();
        let over = enabled && response.hovered();
        let stops = match (primary, down, over) {
            (true, true, _) => theme::PRIMARY_DOWN,
            (true, false, true) => theme::PRIMARY_HOVER,
            (true, false, false) => theme::PRIMARY,
            (false, true, _) => theme::BUTTON_DOWN,
            (false, false, true) => theme::BUTTON_HOVER,
            (false, false, false) => theme::BUTTON,
        };
        let border = if primary {
            theme::PRIMARY_BORDER
        } else {
            theme::BORDER
        };
        let rounding = Rounding::same(theme::RADIUS_BUTTON);
        theme::panel(ui.painter(), rect, rounding, stops, border);
        ui.painter()
            .galley(rect.center() - 0.5 * galley.size(), galley, colour);
        if !enabled {
            ui.painter()
                .rect_filled(rect, rounding, Color32::from_white_alpha(150));
        }
        if response.has_focus() {
            ui.painter().rect_stroke(
                rect.expand(2.0),
                Rounding::same(theme::RADIUS_BUTTON + 2.0),
                Stroke::new(1.5_f32, theme::LINK),
            );
        }
    }
    if enabled {
        response.on_hover_cursor(egui::CursorIcon::PointingHand)
    } else {
        response
    }
}

pub fn button(ui: &mut Ui, words: &str) -> Response {
    gradient_button(ui, words, false, true)
}

pub fn primary_button(ui: &mut Ui, words: &str) -> Response {
    gradient_button(ui, words, true, true)
}

pub fn button_if(ui: &mut Ui, enabled: bool, primary: bool, words: &str) -> Response {
    gradient_button(ui, words, primary, enabled)
}

/// Words that lead somewhere, in the link colour, underlined under the
/// pointer.
pub fn link(ui: &mut Ui, words: &str, font: FontId) -> Response {
    let galley = ui
        .painter()
        .layout_no_wrap(words.to_owned(), font, theme::LINK);
    let (rect, response) = ui.allocate_exact_size(galley.size(), Sense::click());
    response.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Link, true, words));
    if ui.is_rect_visible(rect) {
        ui.painter().galley(rect.min, galley, theme::LINK);
        if response.hovered() || response.has_focus() {
            let y = rect.bottom() - 1.0;
            ui.painter().line_segment(
                [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
                Stroke::new(1.0_f32, theme::LINK),
            );
        }
    }
    response.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// The label of a status: its name on its tint. The name is always there,
/// so the colour never has to be read alone.
pub fn status_pill(ui: &mut Ui, status: Status) -> Response {
    let (tint, colour) = theme::status_tint(status);
    pill(ui, status.label(), tint, colour)
}

pub fn pill(ui: &mut Ui, words: &str, tint: Color32, colour: Color32) -> Response {
    let galley =
        ui.painter()
            .layout_no_wrap(words.to_owned(), theme::semibold(theme::META), colour);
    let size = egui::vec2(galley.size().x + 16.0, 20.0);
    let (rect, response) = ui.allocate_exact_size(size, Sense::hover());
    if ui.is_rect_visible(rect) {
        ui.painter()
            .rect_filled(rect, Rounding::same(theme::RADIUS_CHIP), tint);
        ui.painter()
            .galley(rect.center() - 0.5 * galley.size(), galley, colour);
    }
    response
}

/// One row of the navigation pane.
pub fn nav_item(ui: &mut Ui, words: &str, selected: bool) -> Response {
    let (rect, response) =
        ui.allocate_exact_size(egui::vec2(ui.available_width(), 34.0), Sense::click());
    response.widget_info(|| {
        egui::WidgetInfo::selected(egui::WidgetType::SelectableLabel, true, selected, words)
    });
    if ui.is_rect_visible(rect) {
        let rounding = Rounding::same(theme::RADIUS_BUTTON);
        if selected {
            theme::panel(
                ui.painter(),
                rect,
                rounding,
                theme::NAV_SELECTED,
                theme::NAV_SELECTED_BORDER,
            );
        } else if response.hovered() || response.has_focus() {
            ui.painter()
                .rect_filled(rect, rounding, Color32::from_white_alpha(120));
        }
        let (font, colour) = if selected {
            (theme::bold(theme::BODY), theme::NAV_SELECTED_TEXT)
        } else {
            (theme::regular(theme::BODY), theme::NAV_TEXT)
        };
        let galley = ui.painter().layout_no_wrap(words.to_owned(), font, colour);
        let at = Pos2::new(rect.left() + 12.0, rect.center().y - 0.5 * galley.size().y);
        ui.painter().galley(at, galley, colour);
    }
    response.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// A bar that is `fraction` full.
pub fn bar(ui: &mut Ui, fraction: f32, fill: Color32) -> Response {
    let (rect, response) =
        ui.allocate_exact_size(egui::vec2(ui.available_width(), 8.0), Sense::hover());
    if ui.is_rect_visible(rect) {
        let rounding = Rounding::same(4.0);
        ui.painter().rect_filled(rect, rounding, theme::BAR_TRACK);
        let width = rect.width() * fraction.clamp(0.0, 1.0);
        if width >= 1.0 {
            let filled = Rect::from_min_size(rect.min, egui::vec2(width.max(8.0), rect.height()));
            ui.painter().rect_filled(filled, rounding, fill);
        }
    }
    response
}

/// A shield with an exclamation mark, `size` wide, centred on `centre`.
pub fn shield(painter: &egui::Painter, centre: Pos2, size: f32, fill: Color32) {
    let unit = size / 16.0;
    let at = |x: f32, y: f32| centre + unit * egui::vec2(x - 8.0, y - 8.0);
    let outline = vec![
        at(8.0, 1.0),
        at(14.0, 3.5),
        at(14.0, 8.0),
        at(13.2, 10.8),
        at(11.2, 13.2),
        at(8.0, 15.0),
        at(4.8, 13.2),
        at(2.8, 10.8),
        at(2.0, 8.0),
        at(2.0, 3.5),
    ];
    painter.add(Shape::convex_polygon(outline, fill, Stroke::NONE));
    let mark = Stroke::new(1.8 * unit, Color32::WHITE);
    painter.line_segment([at(8.0, 4.8), at(8.0, 9.2)], mark);
    painter.line_segment([at(8.0, 11.0), at(8.0, 11.8)], mark);
}

/// A flag on a pole, in `rect`.
pub fn flag(painter: &egui::Painter, rect: Rect, fill: Color32, line: Color32) {
    let unit = rect.width().min(rect.height()) / 16.0;
    let at = |x: f32, y: f32| rect.center() + unit * egui::vec2(x - 8.0, y - 8.0);
    painter.add(Shape::convex_polygon(
        vec![at(3.5, 2.0), at(13.0, 5.0), at(3.5, 8.0)],
        fill,
        Stroke::new(1.0_f32, line),
    ));
    painter.line_segment([at(3.5, 1.5), at(3.5, 14.5)], Stroke::new(1.4 * unit, line));
}

/// What a page shows when there is nothing to list, and why.
pub fn empty(ui: &mut Ui, title: &str, detail: &str) {
    ui.add_space(28.0);
    ui.vertical_centered(|ui| {
        text(ui, title, theme::semibold(theme::SECTION), theme::HEADING);
        ui.add_space(2.0);
        muted(ui, detail);
    });
    ui.add_space(28.0);
}

/// `words` on one line, cut short with an ellipsis if wider than `width`.
pub fn elided(
    ui: &Ui,
    words: &str,
    font: FontId,
    colour: Color32,
    width: f32,
) -> std::sync::Arc<egui::Galley> {
    let mut job = egui::text::LayoutJob::simple_singleline(words.to_owned(), font, colour);
    job.wrap.max_width = width.max(0.0);
    job.wrap.max_rows = 1;
    job.wrap.break_anywhere = true;
    ui.fonts(|fonts| fonts.layout_job(job))
}

/// One of a row of choices, of which one is chosen.
pub fn choice(ui: &mut Ui, words: &str, chosen: bool) -> Response {
    let (font, colour) = if chosen {
        (theme::semibold(theme::UI), theme::NAV_SELECTED_TEXT)
    } else {
        (theme::regular(theme::UI), theme::NAV_TEXT)
    };
    let galley = ui.painter().layout_no_wrap(words.to_owned(), font, colour);
    let (rect, response) =
        ui.allocate_exact_size(egui::vec2(galley.size().x + 22.0, 28.0), Sense::click());
    response.widget_info(|| {
        egui::WidgetInfo::selected(egui::WidgetType::RadioButton, true, chosen, words)
    });
    if ui.is_rect_visible(rect) {
        let rounding = Rounding::same(theme::RADIUS_BUTTON);
        if chosen {
            theme::panel(
                ui.painter(),
                rect,
                rounding,
                theme::NAV_SELECTED,
                theme::NAV_SELECTED_BORDER,
            );
        } else if response.hovered() || response.has_focus() {
            ui.painter().rect(
                rect,
                rounding,
                theme::SURFACE,
                Stroke::new(1.0_f32, theme::BORDER),
            );
        }
        ui.painter()
            .galley(rect.center() - 0.5 * galley.size(), galley, colour);
    }
    response.on_hover_cursor(egui::CursorIcon::PointingHand)
}

/// The band behind the column titles of a table, drawn where the table
/// is about to start.
pub fn table_head_band(ui: &Ui, height: f32) {
    let rect = Rect::from_min_size(ui.cursor().min, egui::vec2(ui.available_width(), height));
    let top = Rounding {
        nw: theme::RADIUS_CARD - 1.0,
        ne: theme::RADIUS_CARD - 1.0,
        sw: 0.0,
        se: 0.0,
    };
    theme::fill_gradient(ui.painter(), rect, top, theme::TABLE_HEAD);
    ui.painter().line_segment(
        [rect.left_bottom(), rect.right_bottom()],
        Stroke::new(1.0_f32, theme::BORDER),
    );
}

/// The title of a table column.
pub fn column_title(ui: &mut Ui, words: &str) -> Response {
    text(ui, words, theme::semibold(theme::META), theme::TEXT_MUTED)
}

/// The panel a table sits in. Each table on a page needs a name of its
/// own, and nothing in it is drawn over the panel's border.
pub fn table_card<R>(ui: &mut Ui, name: &str, add: impl FnOnce(&mut Ui) -> R) -> R {
    ui.push_id(name, |ui| {
        card(ui, Margin::same(1.0), |ui| {
            let inside = ui.max_rect().intersect(ui.clip_rect());
            ui.set_clip_rect(inside);
            let result = add(ui);
            // The shading of the last row reaches a little below it.
            ui.add_space(3.0);
            result
        })
        .inner
    })
    .inner
}
