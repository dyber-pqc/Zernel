// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! Findings: a table with a filter, and below it everything about the
//! one that is selected, with its fix.

use crate::app::{is_system, Action, Show, View};
use crate::data::Snapshot;
use crate::pages::{at_stake, fix_state};
use crate::theme;
use crate::widgets;
use egui::{Align, Layout, Margin, Ui};
use egui_extras::{Column, TableBuilder};
use zernel_pqcd::fix::Fix;
use zernel_pqcd::model::Finding;

const HEAD: f32 = 30.0;
const ROW: f32 = 32.0;

const CHOICES: [(Show, &str); 4] = [
    (Show::All, "All"),
    (Show::Fixable, "Fix available"),
    (Show::Waiting, "Waiting on others"),
    (Show::Protected, "Protected"),
];

fn matches(finding: &Finding, needle: &str) -> bool {
    needle.is_empty()
        || [&finding.title, &finding.area, &finding.summary, &finding.id]
            .iter()
            .any(|text| text.to_lowercase().contains(needle))
        || finding.status.label().to_lowercase().contains(needle)
        || finding
            .evidence
            .iter()
            .any(|line| line.to_lowercase().contains(needle))
}

pub fn show(
    ui: &mut Ui,
    data: &Snapshot,
    view: &mut View,
    area: Option<&str>,
    fixes_usable: bool,
    actions: &mut Vec<Action>,
) {
    let Some(report) = &data.report else {
        return;
    };
    let in_area: Vec<&Finding> = report
        .findings
        .iter()
        .filter(|finding| area.is_none_or(|area| finding.area == area))
        .collect();

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        ui.add(
            egui::TextEdit::singleline(&mut view.filter)
                .hint_text("Filter")
                .font(theme::regular(theme::UI))
                .desired_width(230.0)
                .margin(Margin::symmetric(8.0, 6.0)),
        );
        ui.add_space(8.0);
        for (show, words) in CHOICES {
            let count = in_area
                .iter()
                .filter(|finding| show.matches(finding))
                .count();
            if widgets::choice(ui, &format!("{words} ({count})"), view.show == show).clicked() {
                view.show = show;
            }
        }
    });
    ui.add_space(6.0);

    let needle = view.filter.trim().to_lowercase();
    let rows: Vec<&Finding> = in_area
        .iter()
        .copied()
        .filter(|finding| view.show.matches(finding) && matches(finding, &needle))
        .collect();

    widgets::table_card(ui, "findings", |ui| {
        ui.set_width(ui.available_width());
        if rows.is_empty() {
            let why = if in_area.is_empty() {
                "The scan found nothing to look at here."
            } else {
                "Nothing matches the filter."
            };
            widgets::empty(ui, "No findings to show", why);
            return;
        }
        widgets::table_head_band(ui, HEAD);
        let mut table = TableBuilder::new(ui)
            .striped(true)
            .resizable(false)
            .vscroll(false)
            .sense(egui::Sense::click())
            .cell_layout(Layout::left_to_right(Align::Center))
            .column(Column::exact(168.0))
            .column(Column::remainder().at_least(220.0).clip(true));
        if area.is_none() {
            table = table.column(Column::exact(110.0));
        }
        table
            .column(Column::exact(150.0))
            .column(Column::exact(140.0))
            .header(HEAD, |mut header| {
                let mut title = |words: &str, indent: f32| {
                    header.col(|ui| {
                        ui.add_space(indent);
                        widgets::column_title(ui, words);
                    });
                };
                title("Status", 14.0);
                title("Finding", 0.0);
                if area.is_none() {
                    title("Area", 0.0);
                }
                title("At stake", 0.0);
                title("Fix", 0.0);
            })
            .body(|body| {
                body.rows(ROW, rows.len(), |mut row| {
                    let finding = rows[row.index()];
                    let selected = view.selected.as_deref() == Some(finding.id.as_str());
                    row.set_selected(selected);
                    row.col(|ui| {
                        ui.add_space(14.0);
                        widgets::status_pill(ui, finding.status);
                    });
                    row.col(|ui| {
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(&finding.title)
                                    .font(theme::regular(theme::BODY)),
                            )
                            .truncate()
                            .selectable(false),
                        );
                    });
                    if area.is_none() {
                        row.col(|ui| {
                            ui.add(
                                egui::Label::new(
                                    egui::RichText::new(&finding.area)
                                        .font(theme::regular(theme::UI)),
                                )
                                .selectable(false),
                            );
                        });
                    }
                    row.col(|ui| {
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(at_stake(finding.exposure))
                                    .font(theme::regular(theme::UI))
                                    .color(theme::TEXT_MUTED),
                            )
                            .selectable(false),
                        );
                    });
                    row.col(|ui| {
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(fix_state(finding))
                                    .font(theme::regular(theme::UI)),
                            )
                            .selectable(false),
                        );
                    });
                    if row.response().clicked() {
                        view.selected = if selected {
                            None
                        } else {
                            Some(finding.id.clone())
                        };
                    }
                });
            });
    });

    let selected = view
        .selected
        .as_deref()
        .and_then(|id| in_area.iter().copied().find(|finding| finding.id == id));
    ui.add_space(8.0);
    match selected {
        Some(finding) => detail(ui, data, finding, fixes_usable, actions),
        None if !rows.is_empty() => {
            widgets::muted(
                ui,
                "Select a finding to see what was measured and what can be done.",
            );
        }
        None => {}
    }
}

/// A heading and the lines under it.
fn block(ui: &mut Ui, heading: &str, add: impl FnOnce(&mut Ui)) {
    ui.add_space(6.0);
    widgets::caption(ui, heading, theme::TEXT_MUTED);
    add(ui);
}

fn wrapped(ui: &mut Ui, words: &str) {
    ui.add(
        egui::Label::new(
            egui::RichText::new(words)
                .font(theme::regular(theme::BODY))
                .color(theme::TEXT),
        )
        .wrap(),
    );
}

fn detail(
    ui: &mut Ui,
    data: &Snapshot,
    finding: &Finding,
    fixes_usable: bool,
    actions: &mut Vec<Action>,
) {
    widgets::card(ui, Margin::symmetric(18.0, 16.0), |ui| {
        ui.set_width(ui.available_width());
        ui.spacing_mut().item_spacing.y = 5.0;
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(&finding.title)
                    .font(theme::semibold(theme::SECTION))
                    .color(theme::HEADING),
            );
            ui.add_space(4.0);
            widgets::status_pill(ui, finding.status);
        });
        wrapped(ui, &finding.summary);

        if !finding.evidence.is_empty() {
            block(ui, "What was measured", |ui| {
                for line in &finding.evidence {
                    ui.horizontal_top(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        widgets::label(ui, "-");
                        wrapped(ui, line);
                    });
                }
            });
        }
        if !finding.advice.is_empty() {
            block(ui, "What to do", |ui| wrapped(ui, &finding.advice));
        }
        if let Some(reason) = &finding.waiting_on {
            block(ui, "Waiting on", |ui| wrapped(ui, reason));
        }
        let fix = finding
            .fix
            .as_deref()
            .and_then(|id| data.fixes.iter().find(|fix| fix.id == id));
        if let Some(fix) = fix {
            if finding.fix_applied || !finding.status.is_protected() {
                block(ui, "Fix", |ui| {
                    offer(ui, data, finding, fix, fixes_usable, actions)
                });
            }
        }
    });
}

/// The fix of a finding: the button that applies it or takes it out, and
/// the command that does the same.
fn offer(
    ui: &mut Ui,
    data: &Snapshot,
    finding: &Finding,
    fix: &Fix,
    fixes_usable: bool,
    actions: &mut Vec<Action>,
) {
    widgets::strong(ui, &fix.title);
    wrapped(ui, &fix.description);
    ui.add_space(4.0);
    if !is_system(fix) {
        wrapped(ui, "This one works on your own files with your own key, so you run it yourself in a terminal:");
        command(ui, &fix.apply_command, actions);
        return;
    }
    let (words, apply, command_line) = if finding.fix_applied {
        ("Take out", false, &fix.revert_command)
    } else {
        ("Apply fix", true, &fix.apply_command)
    };
    ui.horizontal(|ui| {
        if widgets::button_if(ui, fixes_usable, apply, words).clicked() {
            actions.push(Action::Confirm {
                fix: fix.id.clone(),
                apply,
            });
        }
        ui.add_space(6.0);
        if finding.fix_applied {
            widgets::muted(ui, "This fix is in place.");
        } else {
            widgets::muted(ui, "You are shown what it changes before anything happens.");
        }
    });
    if data.direct {
        widgets::muted(ui, "The readiness service is not running, so this cannot be done from here. In a terminal:");
    } else {
        widgets::muted(ui, "The same from a terminal:");
    }
    command(ui, command_line, actions);
}

/// A command to type, with a button that copies it.
fn command(ui: &mut Ui, line: &str, actions: &mut Vec<Action>) {
    ui.horizontal(|ui| {
        egui::Frame::none()
            .fill(theme::rgb(0xf2f6f9))
            .stroke(egui::Stroke::new(1.0_f32, theme::ROW_LINE))
            .rounding(egui::Rounding::same(4.0))
            .inner_margin(Margin::symmetric(9.0, 6.0))
            .show(ui, |ui| widgets::code(ui, line));
        if widgets::button(ui, "Copy").clicked() {
            actions.push(Action::Copy(line.to_string()));
        }
    });
}
