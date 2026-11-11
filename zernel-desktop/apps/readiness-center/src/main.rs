// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! Zernel Readiness Center: the post-quantum readiness console of this
//! machine.
//!
//! A native window laid out like a server management console: a header
//! strip, a navigation pane, a dashboard of tiles and tables with
//! filters. Everything it shows comes from the readiness service
//! `zernel-pqcd`, and every change it makes goes through that service,
//! which asks for an administrator. There is no logic about cryptography
//! in this program.
//!
//! It is built with the toolkit of QuantaWatch Desktop, Dyber's posture
//! management product, whose pages are being brought into this console.

mod app;
mod data;
mod pages;
mod theme;
mod widgets;

fn main() -> eframe::Result<()> {
    match std::env::args().nth(1).as_deref() {
        None => {}
        Some("--version") => {
            println!("zernel-readiness-center {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        Some(other) => {
            eprintln!("zernel-readiness-center: unknown option {other}");
            eprintln!("usage: zernel-readiness-center [--version]");
            std::process::exit(2);
        }
    }
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Quantum Readiness Center")
            // The desktop file of the same name gives the window its icon.
            .with_app_id("org.dyber.zernel.readiness-center")
            .with_inner_size([1240.0, 820.0])
            .with_min_inner_size([980.0, 620.0])
            // The toolkit would shrink the window to what it takes for
            // the size of the screen. On Wayland with a display scale
            // such as 105% it takes the screen for half its size, and
            // the window opened at 800 by 500. The window manager keeps
            // windows on the screen without that.
            .with_clamp_size_to_monitor_size(false),
        ..Default::default()
    };
    eframe::run_native(
        "Quantum Readiness Center",
        options,
        Box::new(|creation| Ok(Box::new(app::App::new(creation)))),
    )
}
