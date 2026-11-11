// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! The dashboard: what to do next, where the machine stands, and one
//! tile for each area that was looked at.

use crate::app::{Action, Page, Show};
use crate::data::Snapshot;
use crate::pages::{brief, plural, when};
use crate::theme;
use crate::widgets;
use egui::{Align, Align2, Layout, Margin, Pos2, Rect, Rounding, Sense, Stroke, Ui, UiBuilder};
use zernel_pqcd::model::{Finding, Report, Status};

const GAP: f32 = 16.0;
const TOP_ROW: f32 = 190.0;

pub fn show(ui: &mut Ui, data: &Snapshot, actions: &mut Vec<Action>) {
    let Some(report) = &data.report else {
        return;
    };
    let full = ui.available_width();
    let left = ((full - GAP) * 1.4 / 2.4).floor();
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = GAP;
        welcome(ui, egui::vec2(left, TOP_ROW), report, actions);
        readiness(ui, egui::vec2(full - GAP - left, TOP_ROW), report);
    });
    ui.add_space(10.0);
    attention(ui, report, actions);
    ui.add_space(10.0);
    widgets::section(ui, "Areas");
    ui.add_space(4.0);
    tiles(ui, report, actions);
    ui.add_space(6.0);
    widgets::section(ui, "CNSA 2.0 dates");
    ui.add_space(4.0);
    dates(ui);
}

fn child(ui: &mut Ui, rect: Rect) -> Ui {
    ui.new_child(
        UiBuilder::new()
            .max_rect(rect)
            .layout(Layout::top_down(Align::Min)),
    )
}

/// One numbered step: a link and what it is about. True if it was chosen.
fn step(ui: &mut Ui, number: usize, link: &str, detail: &str) -> bool {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 0.0;
        ui.label(
            egui::RichText::new(format!("{number}.  "))
                .font(theme::regular(theme::BODY))
                .color(theme::TEXT_MUTED),
        );
        let chosen = widgets::link(ui, link, theme::semibold(theme::BODY)).clicked();
        let room = ui.available_width();
        let galley = widgets::elided(
            ui,
            &format!(": {detail}"),
            theme::regular(theme::BODY),
            theme::TEXT_MUTED,
            room,
        );
        let (rect, _) = ui.allocate_exact_size(galley.size(), Sense::hover());
        ui.painter().galley(rect.min, galley, theme::TEXT_MUTED);
        chosen
    })
    .inner
}

fn welcome(ui: &mut Ui, size: egui::Vec2, report: &Report, actions: &mut Vec<Action>) {
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    let radius = theme::RADIUS_CARD;
    theme::flat_panel(
        ui.painter(),
        rect,
        Rounding::same(radius),
        theme::SURFACE,
        theme::BORDER,
    );
    let block = Rect::from_min_size(rect.min, egui::vec2(170.0, rect.height()));
    theme::fill_gradient(
        ui.painter(),
        block,
        Rounding {
            nw: radius,
            sw: radius,
            ne: 0.0,
            se: 0.0,
        },
        theme::WELCOME_BLOCK,
    );
    ui.painter().rect_stroke(
        rect,
        Rounding::same(radius),
        Stroke::new(1.0_f32, theme::BORDER),
    );

    let mut title = child(ui, block.shrink(18.0));
    widgets::caption(&mut title, "Welcome", theme::ON_DARK_MUTED);
    title.add_space(2.0);
    title.add(
        egui::Label::new(
            egui::RichText::new("Make this machine quantum-ready")
                .font(theme::semibold(theme::TITLE))
                .color(theme::ON_DARK),
        )
        .wrap(),
    );

    let list = Rect::from_min_max(
        Pos2::new(block.right() + 22.0, rect.top() + 24.0),
        rect.max - egui::vec2(18.0, 14.0),
    );
    let mut steps = child(ui, list);
    steps.spacing_mut().item_spacing.y = 13.0;
    let fixable = report
        .findings
        .iter()
        .filter(|finding| Show::Fixable.matches(finding))
        .count();
    let waiting = report
        .findings
        .iter()
        .filter(|finding| Show::Waiting.matches(finding))
        .count();
    if step(
        &mut steps,
        1,
        "Scan this machine",
        &format!("last scanned {}", brief(&report.scanned_at)),
    ) {
        actions.push(Action::Scan);
    }
    let detail = match fixable {
        0 => "none is needed now".to_string(),
        count => format!("{count} can be applied now"),
    };
    if step(&mut steps, 2, "Apply the fixes Zernel has", &detail) {
        actions.push(Action::List(Show::Fixable));
    }
    let detail = format!(
        "{}, {}",
        plural(report.counts.keys as usize, "key", "keys"),
        plural(
            report.counts.certificates as usize,
            "certificate",
            "certificates"
        )
    );
    if step(&mut steps, 3, "Check keys and certificates", &detail) {
        actions.push(Action::Go(Page::Inventory));
    }
    let detail = match waiting {
        0 => "nothing".to_string(),
        count => plural(count, "finding", "findings"),
    };
    if step(&mut steps, 4, "See what waits on other software", &detail) {
        actions.push(Action::List(Show::Waiting));
    }
}

/// A name on the left and its value on the right.
fn pair(ui: &mut Ui, name: &str, value: &str) {
    ui.horizontal(|ui| {
        widgets::muted(ui, name);
        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
            ui.label(
                egui::RichText::new(value)
                    .font(theme::semibold(theme::UI))
                    .color(theme::TEXT),
            );
        });
    });
}

fn readiness(ui: &mut Ui, size: egui::Vec2, report: &Report) {
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    theme::panel(
        ui.painter(),
        rect,
        Rounding::same(theme::RADIUS_CARD),
        theme::PANEL_SOFT,
        theme::BORDER,
    );
    let mut inside = child(ui, rect.shrink2(egui::vec2(18.0, 15.0)));
    inside.spacing_mut().item_spacing.y = 6.0;
    widgets::caption(&mut inside, "Readiness", theme::TEXT_MUTED);
    inside.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 7.0;
        ui.with_layout(Layout::left_to_right(Align::BOTTOM), |ui| {
            ui.label(
                egui::RichText::new(report.score.value.to_string())
                    .font(theme::semibold(30.0))
                    .color(theme::HEADING),
            );
            ui.label(
                egui::RichText::new("of 100")
                    .font(theme::regular(theme::SECTION))
                    .color(theme::TEXT_MUTED),
            );
        });
    });
    widgets::bar(
        &mut inside,
        report.score.value as f32 / 100.0,
        theme::BAR_FILL,
    );
    inside.add_space(2.0);
    pair(
        &mut inside,
        "Weighted points protected",
        &format!("{} of {}", report.score.earned, report.score.possible),
    );
    pair(
        &mut inside,
        "Waiting on other software",
        &plural(report.score.waiting as usize, "point", "points"),
    );
    pair(&mut inside, "Scanned", &when(&report.scanned_at));
}

/// The one thing to look at now, if there is one.
fn attention(ui: &mut Ui, report: &Report, actions: &mut Vec<Action>) {
    let fixable: Vec<&Finding> = report
        .findings
        .iter()
        .filter(|finding| Show::Fixable.matches(finding))
        .collect();
    let weak = report
        .findings
        .iter()
        .filter(|finding| finding.status == Status::Weak)
        .count();
    let waiting = report
        .findings
        .iter()
        .filter(|finding| Show::Waiting.matches(finding))
        .count();
    let rounding = Rounding::same(theme::RADIUS_CARD);
    let margin = Margin::symmetric(16.0, 10.0);

    let (stops, border, colour, icon, headline, rest, button, action) = if !fixable.is_empty() {
        let names: Vec<&str> = fixable
            .iter()
            .map(|finding| finding.title.as_str())
            .collect();
        (
            theme::NOTICE,
            theme::NOTICE_BORDER,
            theme::NOTICE_TEXT,
            Some(theme::WARN),
            format!(
                "{} can be fixed now.",
                plural(fixable.len(), "finding", "findings")
            ),
            names.join(", "),
            Some(("Review fixes", true)),
            Action::List(Show::Fixable),
        )
    } else if weak > 0 {
        (
            theme::ERROR,
            theme::ERROR_BORDER,
            theme::ERROR_TEXT,
            Some(theme::rgb(0xb5402a)),
            format!(
                "{} weak today.",
                if weak == 1 {
                    "1 finding is".to_string()
                } else {
                    format!("{weak} findings are")
                }
            ),
            "Zernel has no fix for these: each says what to do by hand.".to_string(),
            Some(("Show findings", false)),
            Action::List(Show::All),
        )
    } else {
        (
            theme::GOOD,
            theme::GOOD_BORDER,
            theme::GOOD_TEXT,
            None,
            "Nothing to fix now.".to_string(),
            match waiting {
                0 => String::new(),
                count => format!(
                    "{} on software that does not exist yet.",
                    if count == 1 {
                        "1 finding waits".to_string()
                    } else {
                        format!("{count} findings wait")
                    }
                ),
            },
            (waiting > 0).then_some(("Show them", false)),
            Action::List(Show::Waiting),
        )
    };

    widgets::gradient_frame(ui, stops, Some(border), rounding, margin, |ui| {
        ui.horizontal(|ui| {
            ui.set_width(ui.available_width());
            if let Some(fill) = icon {
                let (rect, _) = ui.allocate_exact_size(egui::vec2(22.0, 32.0), Sense::hover());
                widgets::shield(ui.painter(), rect.center(), 22.0, fill);
                ui.add_space(4.0);
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if let Some((words, primary)) = button {
                    if widgets::button_if(ui, true, primary, words).clicked() {
                        actions.push(action.clone());
                    }
                    ui.add_space(6.0);
                }
                ui.with_layout(Layout::left_to_right(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    ui.label(
                        egui::RichText::new(&headline)
                            .font(theme::bold(theme::BODY))
                            .color(colour),
                    );
                    let room = ui.available_width();
                    let galley =
                        widgets::elided(ui, &rest, theme::regular(theme::BODY), colour, room);
                    let (rect, _) = ui.allocate_exact_size(galley.size(), Sense::hover());
                    ui.painter().galley(rect.min, galley, colour);
                });
            });
        });
    });
}

const TILE_HEAD: f32 = 38.0;
const TILE_ROW: f32 = 29.0;

fn tiles(ui: &mut Ui, report: &Report, actions: &mut Vec<Action>) {
    let mut areas: Vec<(&str, Vec<&Finding>)> = Vec::new();
    for finding in &report.findings {
        match areas.iter_mut().find(|(name, _)| *name == finding.area) {
            Some((_, list)) => list.push(finding),
            None => areas.push((&finding.area, vec![finding])),
        }
    }
    let gap = 14.0;
    let width = ((ui.available_width() - 2.0 * gap) / 3.0).floor();
    for row in areas.chunks(3) {
        let rows = row.iter().map(|(_, list)| list.len()).max().unwrap_or(0);
        let height = TILE_HEAD + 6.0 + rows as f32 * TILE_ROW + 6.0;
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for (area, list) in row {
                tile(ui, egui::vec2(width, height), area, list, actions);
            }
        });
        ui.add_space(gap - ui.spacing().item_spacing.y);
    }
}

/// A finding's title without the name of the tile it is in:
/// "SSH server: key exchange" under SSH is "Server: key exchange".
fn short_title(area: &str, title: &str) -> String {
    let rest = title
        .strip_prefix(area)
        .and_then(|rest| rest.strip_prefix(": ").or_else(|| rest.strip_prefix(' ')))
        .filter(|rest| !rest.is_empty());
    match rest {
        Some(rest) => {
            let mut letters = rest.chars();
            letters
                .next()
                .map(|first| first.to_uppercase().chain(letters).collect())
                .unwrap_or_default()
        }
        None => title.to_string(),
    }
}

fn tile(
    ui: &mut Ui,
    size: egui::Vec2,
    area: &str,
    findings: &[&Finding],
    actions: &mut Vec<Action>,
) {
    let (rect, _) = ui.allocate_exact_size(size, Sense::hover());
    let radius = theme::RADIUS_CARD;
    theme::flat_panel(
        ui.painter(),
        rect,
        Rounding::same(radius),
        theme::SURFACE,
        theme::BORDER,
    );

    // The header takes the colour of the worst finding, and says how many
    // there are. The rows below name each status in words.
    let worst = findings
        .iter()
        .map(|finding| finding.status)
        .min()
        .unwrap_or(Status::Unknown);
    let head = Rect::from_min_size(rect.min, egui::vec2(rect.width(), TILE_HEAD));
    let response = ui.interact(head, ui.id().with(("tile", area)), Sense::click());
    response.widget_info(|| {
        egui::WidgetInfo::labeled(
            egui::WidgetType::Link,
            true,
            format!("{area}, {} findings", findings.len()),
        )
    });
    theme::fill_gradient(
        ui.painter(),
        head,
        Rounding {
            nw: radius,
            ne: radius,
            sw: 0.0,
            se: 0.0,
        },
        theme::status_header(worst),
    );
    ui.painter().rect_stroke(
        rect,
        Rounding::same(radius),
        Stroke::new(1.0_f32, theme::BORDER),
    );
    let font = theme::semibold(theme::BODY);
    ui.painter().text(
        head.left_center() + egui::vec2(14.0, 0.0),
        Align2::LEFT_CENTER,
        area,
        font.clone(),
        theme::ON_DARK,
    );
    ui.painter().text(
        head.right_center() - egui::vec2(14.0, 0.0),
        Align2::RIGHT_CENTER,
        findings.len().to_string(),
        font,
        theme::ON_DARK,
    );
    if response
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .clicked()
    {
        actions.push(Action::Go(Page::Area(area.to_string())));
    }

    let body = Rect::from_min_max(
        Pos2::new(rect.left() + 14.0, head.bottom() + 6.0),
        rect.max - egui::vec2(14.0, 6.0),
    );
    let mut inside = child(ui, body);
    inside.spacing_mut().item_spacing.y = 0.0;
    for (index, finding) in findings.iter().enumerate() {
        let (row, response) =
            inside.allocate_exact_size(egui::vec2(body.width(), TILE_ROW), Sense::click());
        response.widget_info(|| {
            egui::WidgetInfo::labeled(
                egui::WidgetType::Link,
                true,
                format!("{}: {}", finding.title, finding.status.label()),
            )
        });
        let painter = inside.painter();
        if response.hovered() || response.has_focus() {
            painter.rect_filled(row.expand2(egui::vec2(8.0, 0.0)), 3.0, theme::ROW_HOVER);
        }
        let (tint, colour) = theme::status_tint(finding.status);
        let label = painter.layout_no_wrap(
            finding.status.label().to_owned(),
            theme::semibold(theme::META),
            colour,
        );
        let pill = Rect::from_min_size(
            Pos2::new(row.right() - label.size().x - 16.0, row.center().y - 10.0),
            egui::vec2(label.size().x + 16.0, 20.0),
        );
        painter.rect_filled(pill, Rounding::same(theme::RADIUS_CHIP), tint);
        painter.galley(pill.center() - 0.5 * label.size(), label, colour);
        let words = short_title(area, &finding.title);
        let title = widgets::elided(
            &inside,
            &words,
            theme::regular(theme::UI),
            theme::TEXT,
            pill.left() - row.left() - 10.0,
        );
        painter.galley(
            Pos2::new(row.left(), row.center().y - 0.5 * title.size().y),
            title,
            theme::TEXT,
        );
        if index + 1 < findings.len() {
            painter.line_segment(
                [row.left_bottom(), row.right_bottom()],
                Stroke::new(1.0_f32, theme::ROW_LINE),
            );
        }
        let response = response.on_hover_text(format!("{}. {}", finding.title, finding.summary));
        if response
            .on_hover_cursor(egui::CursorIcon::PointingHand)
            .clicked()
        {
            actions.push(Action::Open {
                area: area.to_string(),
                finding: finding.id.clone(),
            });
        }
    }
}

/// The dates the NSA has set for US national security systems, for
/// reference. They are public and the same for everyone: nothing here is
/// measured, and the console says so.
const DATES: [(&str, &str); 4] = [
    (
        "2027",
        "New national security systems are bought with CNSA 2.0 algorithms",
    ),
    (
        "2030",
        "Software and firmware signing, and network equipment, use CNSA 2.0 only",
    ),
    (
        "2033",
        "Web servers, browsers, cloud services and operating systems use CNSA 2.0 only",
    ),
    (
        "2035",
        "All national security systems are quantum-resistant",
    ),
];

fn dates(ui: &mut Ui) {
    widgets::card(ui, Margin::symmetric(18.0, 14.0), |ui| {
        ui.set_width(ui.available_width());
        let gap = 18.0;
        let width = ((ui.available_width() - 3.0 * gap) / 4.0).floor();
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for (year, what) in DATES {
                ui.allocate_ui_with_layout(
                    egui::vec2(width, 0.0),
                    Layout::top_down(Align::Min),
                    |ui| {
                        ui.set_width(width);
                        ui.label(
                            egui::RichText::new(year)
                                .font(theme::semibold(theme::TITLE))
                                .color(theme::HEADING),
                        );
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(what)
                                    .font(theme::regular(theme::UI))
                                    .color(theme::TEXT),
                            )
                            .wrap(),
                        );
                    },
                );
            }
        });
        ui.add_space(6.0);
        widgets::small(
            ui,
            "Set by the NSA for US national security systems (CNSA 2.0). Shown for reference: this console does not assess compliance with them.",
        );
    });
}

#[cfg(test)]
mod tests {
    use super::short_title;

    #[test]
    fn a_tile_row_does_not_repeat_the_name_of_its_tile() {
        assert_eq!(
            short_title("SSH", "SSH server: key exchange"),
            "Server: key exchange"
        );
        assert_eq!(short_title("SSH", "SSH: user keys"), "User keys");
        assert_eq!(short_title("TLS", "TLS: nginx"), "Nginx");
        assert_eq!(
            short_title("Packages", "Software packages: signatures"),
            "Software packages: signatures"
        );
        assert_eq!(
            short_title("Certificates", "Certificates on this machine"),
            "On this machine"
        );
        assert_eq!(short_title("VPN", "VPN"), "VPN");
    }
}
