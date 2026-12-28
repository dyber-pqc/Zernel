// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! Keys and certificates: every one the scan found, in a table with a
//! filter. Public keys and certificates only: private keys are not read.

use crate::app::View;
use crate::data::Snapshot;
use crate::pages::{day, kind, plural, when};
use crate::theme;
use crate::widgets;
use egui::{Align, Layout, Margin, Ui};
use egui_extras::{Column, TableBuilder};
use zernel_pqcd::model::Asset;

const HEAD: f32 = 30.0;
const ROW: f32 = 30.0;

fn matches(asset: &Asset, needle: &str) -> bool {
    needle.is_empty()
        || [
            kind(&asset.kind),
            asset.algorithm.as_str(),
            asset.location.as_str(),
            asset.status.label(),
        ]
        .iter()
        .any(|text| text.to_lowercase().contains(needle))
        || asset
            .owner
            .as_deref()
            .is_some_and(|owner| owner.to_lowercase().contains(needle))
}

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

pub fn show(ui: &mut Ui, data: &Snapshot, view: &mut View) {
    let Some(report) = &data.report else {
        return;
    };
    let needle = view.asset_filter.trim().to_lowercase();
    let rows: Vec<&Asset> = report
        .assets
        .iter()
        .filter(|asset| matches(asset, &needle))
        .collect();

    ui.horizontal(|ui| {
        ui.add(
            egui::TextEdit::singleline(&mut view.asset_filter)
                .hint_text("Filter")
                .font(theme::regular(theme::UI))
                .desired_width(230.0)
                .margin(Margin::symmetric(8.0, 6.0)),
        );
        ui.add_space(10.0);
        let counts = &report.counts;
        widgets::muted(
            ui,
            &format!(
                "{}, {} quantum-vulnerable or weak. {}, {} within 90 days of running out.",
                plural(counts.keys as usize, "key", "keys"),
                counts.keys_vulnerable,
                plural(counts.certificates as usize, "certificate", "certificates"),
                counts.certificates_expiring
            ),
        );
    });
    ui.add_space(6.0);

    widgets::table_card(ui, "inventory", |ui| {
        ui.set_width(ui.available_width());
        if rows.is_empty() {
            let why = if report.assets.is_empty() {
                "The scan found no public keys or certificates on this machine."
            } else {
                "Nothing matches the filter."
            };
            widgets::empty(ui, "No keys or certificates to show", why);
            return;
        }
        widgets::table_head_band(ui, HEAD);
        TableBuilder::new(ui)
            .striped(true)
            .resizable(false)
            .vscroll(false)
            .cell_layout(Layout::left_to_right(Align::Center))
            .column(Column::exact(160.0))
            .column(Column::exact(120.0))
            .column(Column::exact(170.0))
            .column(Column::remainder().at_least(200.0).clip(true))
            .column(Column::exact(130.0).clip(true))
            .column(Column::exact(110.0))
            .header(HEAD, |mut header| {
                let mut title = |words: &str, indent: f32| {
                    header.col(|ui| {
                        ui.add_space(indent);
                        widgets::column_title(ui, words);
                    });
                };
                title("Kind", 14.0);
                title("Algorithm", 0.0);
                title("Status", 0.0);
                title("Where", 0.0);
                title("Belongs to", 0.0);
                title("Valid until", 0.0);
            })
            .body(|body| {
                body.rows(ROW, rows.len(), |mut row| {
                    let asset = rows[row.index()];
                    row.col(|ui| {
                        ui.add_space(14.0);
                        cell(ui, kind(&asset.kind), theme::TEXT);
                    });
                    row.col(|ui| {
                        let size = asset
                            .bits
                            .map(|bits| format!("-{bits}"))
                            .unwrap_or_default();
                        cell(ui, &format!("{}{size}", asset.algorithm), theme::TEXT);
                    });
                    row.col(|ui| {
                        widgets::status_pill(ui, asset.status);
                    });
                    row.col(|ui| {
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(&asset.location)
                                    .font(theme::mono(theme::META))
                                    .color(theme::TEXT),
                            )
                            .truncate(),
                        )
                        .on_hover_text(&asset.location);
                    });
                    row.col(|ui| cell(ui, asset.owner.as_deref().unwrap_or(""), theme::TEXT_MUTED));
                    row.col(|ui| {
                        cell(
                            ui,
                            &asset.expires.as_deref().map(day).unwrap_or_default(),
                            theme::TEXT_MUTED,
                        )
                    });
                });
            });
    });
    ui.add_space(6.0);
    widgets::small(
        ui,
        &format!(
            "From the scan of {}. Private keys are never read.",
            when(&report.scanned_at)
        ),
    );
}
