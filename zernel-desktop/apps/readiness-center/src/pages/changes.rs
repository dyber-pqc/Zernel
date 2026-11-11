// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! Changes: every fix applied or taken out and every attempt that
//! failed, with who asked, and how the readiness score moved.

use crate::data::Snapshot;
use crate::pages::when;
use crate::theme;
use crate::widgets;
use egui::{Align, Layout, Margin, Ui};
use egui_extras::{Column, TableBuilder};

const HEAD: f32 = 30.0;
const ROW: f32 = 30.0;

fn cell(ui: &mut Ui, words: &str, colour: egui::Color32) {
    ui.add(
        egui::Label::new(
            egui::RichText::new(words)
                .font(theme::regular(theme::UI))
                .color(colour),
        )
        .truncate(),
    );
}

pub fn show(ui: &mut Ui, data: &Snapshot) {
    if data.direct {
        widgets::card(ui, Margin::same(1.0), |ui| {
            ui.set_width(ui.available_width());
            widgets::empty(
                ui,
                "No history here",
                "The readiness service keeps the record of changes and scans, and it is not running on this machine.",
            );
        });
        return;
    }

    widgets::section(ui, "Fixes applied and taken out");
    ui.add_space(4.0);
    widgets::table_card(ui, "changes", |ui| {
        ui.set_width(ui.available_width());
        let actions = &data.history.actions;
        if actions.is_empty() {
            widgets::empty(
                ui,
                "No changes yet",
                "Nothing has been applied or taken out on this machine.",
            );
            return;
        }
        widgets::table_head_band(ui, HEAD);
        TableBuilder::new(ui)
            .id_salt("changes")
            .striped(true)
            .resizable(false)
            .vscroll(false)
            .cell_layout(Layout::left_to_right(Align::Center))
            .column(Column::exact(150.0))
            .column(Column::exact(90.0))
            .column(Column::exact(170.0))
            .column(Column::exact(90.0))
            .column(Column::exact(90.0))
            .column(Column::remainder().at_least(160.0).clip(true))
            .header(HEAD, |mut header| {
                let mut title = |words: &str, indent: f32| {
                    header.col(|ui| {
                        ui.add_space(indent);
                        widgets::column_title(ui, words);
                    });
                };
                title("When", 14.0);
                title("Change", 0.0);
                title("Fix", 0.0);
                title("Result", 0.0);
                title("Asked by", 0.0);
                title("What happened", 0.0);
            })
            .body(|body| {
                body.rows(ROW, actions.len(), |mut row| {
                    let action = &actions[row.index()];
                    row.col(|ui| {
                        ui.add_space(14.0);
                        cell(ui, &when(&action.at), theme::TEXT);
                    });
                    row.col(|ui| {
                        cell(
                            ui,
                            if action.action == "apply" {
                                "Applied"
                            } else {
                                "Taken out"
                            },
                            theme::TEXT,
                        )
                    });
                    row.col(|ui| {
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(&action.fix).font(theme::mono(theme::META)),
                            )
                            .truncate(),
                        );
                    });
                    row.col(|ui| {
                        if action.ok {
                            widgets::pill(ui, "Done", theme::rgb(0xdff5ee), theme::rgb(0x0b4a3d));
                        } else {
                            widgets::pill(ui, "Failed", theme::rgb(0xfde3dc), theme::rgb(0x8f2a12));
                        }
                    });
                    row.col(|ui| {
                        let who = if action.uid == 0 {
                            "root".to_string()
                        } else {
                            format!("user {}", action.uid)
                        };
                        cell(ui, &who, theme::TEXT_MUTED);
                    });
                    row.col(|ui| {
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(&action.message)
                                    .font(theme::regular(theme::UI)),
                            )
                            .truncate(),
                        )
                        .on_hover_text(&action.message);
                    });
                });
            });
    });

    ui.add_space(12.0);
    widgets::section(ui, "Scans");
    ui.add_space(4.0);
    widgets::table_card(ui, "scans", |ui| {
        ui.set_width(ui.available_width());
        let scores = &data.history.scores;
        if scores.is_empty() {
            widgets::empty(ui, "No scans kept yet", "Scan now to start the record.");
            return;
        }
        widgets::table_head_band(ui, HEAD);
        TableBuilder::new(ui)
            .id_salt("scans")
            .striped(true)
            .resizable(false)
            .vscroll(false)
            .cell_layout(Layout::left_to_right(Align::Center))
            .column(Column::exact(150.0))
            .column(Column::exact(110.0))
            .column(Column::exact(220.0))
            .column(Column::remainder())
            .header(HEAD, |mut header| {
                let mut title = |words: &str, indent: f32| {
                    header.col(|ui| {
                        ui.add_space(indent);
                        widgets::column_title(ui, words);
                    });
                };
                title("When", 14.0);
                title("Readiness", 0.0);
                title("Findings protected", 0.0);
                title("", 0.0);
            })
            .body(|body| {
                body.rows(ROW, scores.len(), |mut row| {
                    let point = &scores[row.index()];
                    row.col(|ui| {
                        ui.add_space(14.0);
                        cell(ui, &when(&point.at), theme::TEXT);
                    });
                    row.col(|ui| cell(ui, &format!("{} of 100", point.score), theme::TEXT));
                    row.col(|ui| {
                        cell(
                            ui,
                            &format!("{} of {}", point.protected, point.findings),
                            theme::TEXT_MUTED,
                        )
                    });
                    row.col(|ui| {
                        let (rect, _) =
                            ui.allocate_exact_size(egui::vec2(160.0, 8.0), egui::Sense::hover());
                        ui.painter().rect_filled(rect, 4.0, theme::BAR_TRACK);
                        let width = rect.width() * point.score.min(100) as f32 / 100.0;
                        if width >= 1.0 {
                            let filled = egui::Rect::from_min_size(
                                rect.min,
                                egui::vec2(width.max(8.0), rect.height()),
                            );
                            ui.painter().rect_filled(filled, 4.0, theme::BAR_FILL);
                        }
                    });
                });
            });
    });
}
