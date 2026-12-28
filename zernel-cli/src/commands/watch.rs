// Copyright (C) 2026 Dyber, Inc. — Proprietary

//! zernel watch: a full-screen view of what zerneld reports.
//!
//! The screen says where its figures come from, and prints a figure only
//! if something measured it. It used to show built-in demo figures when
//! zerneld was not running, and to head zerneld's own simulated figures
//! `[LIVE]`: a machine with no GPU showed four of them, busy. Now:
//!
//! - no zerneld: a message and nothing else. `zernel watch --demo` asks
//!   for the built-in figures, and they are labelled invented;
//! - zerneld with no NVIDIA driver: the screen says there is nothing to
//!   show;
//! - zerneld under `--simulate`: its figures are labelled invented;
//! - anything zerneld does not measure is shown as not measured, never
//!   as zero.

use crate::telemetry::client::{self, TelemetryClient, TelemetrySnapshot};
use anyhow::{bail, Result};
use crossterm::{
    event::{self, Event, KeyCode, KeyEventKind},
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use ratatui::{
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout},
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Gauge, Paragraph},
    Terminal,
};
use std::io;
use tracing::info;

/// What the screen is showing. It decides the label, and what may be
/// printed as a figure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Connected to zerneld, nothing received yet.
    Connecting,
    /// This machine's figures, read by zerneld from nvidia-smi.
    Live,
    /// zerneld was started with `--simulate`: its figures are invented.
    Simulated,
    /// zerneld found no NVIDIA driver and reports nothing.
    NoGpu,
    /// A zerneld that does not say where its figures come from.
    Unlabelled,
    /// `zernel watch --demo`: figures built into this command.
    Demo,
}

impl Mode {
    /// The mode for the `source` field of a snapshot.
    fn of_source(source: Option<&str>) -> Mode {
        match source {
            Some("nvidia-smi") => Mode::Live,
            Some("simulator") => Mode::Simulated,
            Some("none") => Mode::NoGpu,
            _ => Mode::Unlabelled,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Mode::Connecting => " [CONNECTING] ",
            Mode::Live => " [LIVE: this machine, from nvidia-smi] ",
            Mode::Simulated => " [SIMULATED: invented figures, zerneld --simulate] ",
            Mode::NoGpu => " [NO GPU TELEMETRY] ",
            Mode::Unlabelled => " [SOURCE NOT STATED] ",
            Mode::Demo => " [DEMO: invented figures] ",
        }
    }

    /// The figures on screen describe no real machine.
    fn invented(self) -> bool {
        matches!(self, Mode::Simulated | Mode::Demo)
    }

    fn colour(self) -> Color {
        match self {
            Mode::Live => Color::Green,
            Mode::Simulated | Mode::Demo | Mode::Unlabelled => Color::Yellow,
            Mode::Connecting | Mode::NoGpu => Color::White,
        }
    }
}

struct DashboardState {
    mode: Mode,
    tick: u64,
    gpus: Vec<GpuInfo>,
    // The training and scheduler fields are only ever filled by the demo:
    // zerneld has no feed for them.
    loss: f64,
    step: u64,
    total_steps: u64,
    cuda_p50_us: f64,
    cuda_p99_us: f64,
    nccl_p50_ms: f64,
    nccl_p99_ms: f64,
    dataloader_ms: f64,
    pcie_gbps: f64,
    phase: String,
}

struct GpuInfo {
    id: u32,
    /// Memory in use as a share of the total. In the demo, an invented
    /// utilisation.
    percent: u8,
    mem_used_gb: f64,
    mem_total_gb: f64,
}

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

impl DashboardState {
    /// The built-in figures of `zernel watch --demo`. They describe no
    /// machine and are only reachable through that option.
    fn new_demo() -> Self {
        let gpu = |id, percent, mem_used_gb| GpuInfo {
            id,
            percent,
            mem_used_gb,
            mem_total_gb: 80.0,
        };
        Self {
            mode: Mode::Demo,
            tick: 0,
            gpus: vec![
                gpu(0, 94, 78.2),
                gpu(1, 91, 77.8),
                gpu(2, 96, 79.1),
                gpu(3, 93, 78.9),
            ],
            loss: 1.8,
            step: 0,
            total_steps: 10000,
            cuda_p50_us: 142.0,
            cuda_p99_us: 891.0,
            nccl_p50_ms: 34.0,
            nccl_p99_ms: 67.0,
            dataloader_ms: 8.0,
            pcie_gbps: 31.2,
            phase: "GpuCompute".into(),
        }
    }

    fn new_connected() -> Self {
        Self {
            mode: Mode::Connecting,
            tick: 0,
            gpus: Vec::new(),
            loss: 0.0,
            step: 0,
            total_steps: 0,
            cuda_p50_us: 0.0,
            cuda_p99_us: 0.0,
            nccl_p50_ms: 0.0,
            nccl_p99_ms: 0.0,
            dataloader_ms: 0.0,
            pcie_gbps: 0.0,
            phase: String::new(),
        }
    }

    /// Take over what zerneld sent, with the source it states.
    fn apply_snapshot(&mut self, snap: &TelemetrySnapshot) {
        self.tick += 1;
        self.mode = Mode::of_source(snap.source.as_deref());
        self.cuda_p50_us = snap.cuda_latency_p50_us;
        self.cuda_p99_us = snap.cuda_latency_p99_us;
        self.nccl_p50_ms = snap.nccl_allreduce_p50_ms;
        self.nccl_p99_ms = snap.nccl_allreduce_p99_ms;
        self.dataloader_ms = snap.dataloader_wait_p50_ms;

        // One entry per GPU, keyed "pid:gpu". `peak_bytes` is the GPU's
        // total memory when the figures come from nvidia-smi.
        self.gpus = snap
            .gpu_utilization
            .iter()
            .enumerate()
            .filter(|(_, entry)| entry.peak_bytes > 0)
            .map(|(index, entry)| {
                let id = entry
                    .key
                    .rsplit(':')
                    .next()
                    .and_then(|gpu| gpu.parse().ok())
                    .unwrap_or(index as u32);
                let share = entry.current_bytes as f64 / entry.peak_bytes as f64;
                GpuInfo {
                    id,
                    percent: (share * 100.0).clamp(0.0, 100.0) as u8,
                    mem_used_gb: entry.current_bytes as f64 / GIB,
                    mem_total_gb: entry.peak_bytes as f64 / GIB,
                }
            })
            .collect();
        self.gpus.sort_by_key(|gpu| gpu.id);
    }

    /// Advance the demo by one tick.
    fn demo_tick(&mut self) {
        self.tick += 1;
        self.step = (self.step + 3).min(self.total_steps);
        self.loss = (1.8 * (-0.0002 * self.step as f64).exp()).max(0.3);

        for gpu in &mut self.gpus {
            let jitter = ((self.tick * (gpu.id as u64 + 1) * 7) % 6) as i8 - 3;
            gpu.percent = (gpu.percent as i8 + jitter).clamp(85, 99) as u8;
        }

        let phase_cycle = self.tick % 20;
        self.phase = match phase_cycle {
            0..=2 => "DataLoading",
            3..=14 => "GpuCompute",
            15..=16 => "NcclCollective",
            17..=18 => "OptimizerStep",
            _ => "GpuCompute",
        }
        .into();
    }

    /// What to say in place of the GPU gauges when there are none.
    fn gpu_note(&self) -> &'static str {
        match self.mode {
            Mode::NoGpu => {
                " zerneld found no NVIDIA driver on this machine, so there are no GPU figures.\n Nothing is made up in their place."
            }
            _ => " Waiting for GPU data...",
        }
    }

    /// The training panel. Only the demo has anything to put in it.
    fn training_lines(&self) -> Vec<String> {
        if self.mode == Mode::Demo {
            let progress = if self.total_steps > 0 {
                100.0 * self.step as f64 / self.total_steps as f64
            } else {
                0.0
            };
            vec![
                format!(
                    " loss: {:.4}   step: {}/{}",
                    self.loss, self.step, self.total_steps
                ),
                format!(" progress: {progress:.1}%"),
            ]
        } else {
            vec![
                " Not shown here: this screen has no feed from a training run.".into(),
                " A run prints its own loss: zernel run <script>. Past runs: zernel exp list"
                    .into(),
            ]
        }
    }

    /// The probe timings. zerneld measures none of them: its eBPF probes
    /// are not built. Only invented figures exist, and are shown as such.
    fn probe_lines(&self) -> Vec<String> {
        if self.mode.invented() {
            let mut lines = vec![
                format!(
                    " CUDA launch: p50={:.0}us  p99={:.0}us    DataLoader wait: p50={:.0}ms",
                    self.cuda_p50_us, self.cuda_p99_us, self.dataloader_ms
                ),
                format!(
                    " NCCL allreduce: p50={:.0}ms  p99={:.0}ms",
                    self.nccl_p50_ms, self.nccl_p99_ms
                ),
            ];
            if self.mode == Mode::Demo {
                lines[1].push_str(&format!("    PCIe BW: {:.1} GB/s", self.pcie_gbps));
            }
            lines
        } else {
            vec![
                " Not measured. CUDA, NCCL and DataLoader timings need the eBPF probes,".into(),
                " which are not part of this build.".into(),
            ]
        }
    }
}

/// Launch the full-screen view. With `demo`, show the built-in figures
/// instead of asking zerneld.
pub async fn run(demo: bool) -> Result<()> {
    info!("starting watch dashboard");

    let (mut state, mut rx) = if demo {
        (DashboardState::new_demo(), None)
    } else {
        let port = client::ws_port();
        match TelemetryClient::new("127.0.0.1", port).try_connect().await {
            Some(rx) => {
                info!(port, "connected to zerneld");
                (DashboardState::new_connected(), Some(rx))
            }
            None => bail!(
                "zerneld is not running, so there is nothing to watch.\n\n\
                 It reads GPU figures from the NVIDIA driver. Start it with:\n  \
                 sudo systemctl start zerneld\n\
                 On a machine without the NVIDIA driver it does not start: there is nothing to report.\n\n\
                 To see the screen with invented figures: zernel watch --demo"
            ),
        }
    };

    // Set up terminal
    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend)?;

    // Main render loop
    loop {
        match &mut rx {
            Some(receiver) => {
                // Take the newest snapshot without waiting.
                while let Ok(snap) = receiver.try_recv() {
                    state.apply_snapshot(&snap);
                }
            }
            None => state.demo_tick(),
        }

        terminal.draw(|f| render_dashboard(f, &state))?;

        // Handle input (non-blocking, 166ms = ~6fps)
        if event::poll(std::time::Duration::from_millis(166))? {
            if let Event::Key(key) = event::read()? {
                if key.kind == KeyEventKind::Press {
                    match key.code {
                        KeyCode::Char('q') | KeyCode::Esc => break,
                        KeyCode::Char('r') => {
                            state = if rx.is_some() {
                                DashboardState::new_connected()
                            } else {
                                DashboardState::new_demo()
                            };
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    // Restore terminal
    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;

    Ok(())
}

fn panel<'a>(lines: Vec<String>, title: &'a str) -> Paragraph<'a> {
    Paragraph::new(lines.into_iter().map(Line::from).collect::<Vec<_>>())
        .block(Block::default().title(title).borders(Borders::ALL))
}

fn render_dashboard(f: &mut ratatui::Frame, state: &DashboardState) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Length(6),
            Constraint::Length(5),
            Constraint::Length(6),
            Constraint::Min(3),
        ])
        .split(f.area());

    // Title: what this is, and where the figures come from.
    let title = Paragraph::new(Line::from(vec![
        Span::styled(
            " Zernel Watch ",
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            state.mode.label(),
            Style::default()
                .fg(state.mode.colour())
                .add_modifier(Modifier::BOLD),
        ),
    ]))
    .block(Block::default().borders(Borders::ALL));
    f.render_widget(title, chunks[0]);

    // GPUs
    if !state.gpus.is_empty() {
        let gpu_pct = 100 / state.gpus.len().max(1) as u16;
        let gpu_constraints: Vec<Constraint> = state
            .gpus
            .iter()
            .map(|_| Constraint::Percentage(gpu_pct))
            .collect();
        let gpu_chunks = Layout::default()
            .direction(Direction::Horizontal)
            .constraints(gpu_constraints)
            .split(chunks[1]);

        for (i, gpu) in state.gpus.iter().enumerate() {
            // The gauge is memory in use, so a full one is a warning.
            let color = if state.mode == Mode::Demo {
                Color::Yellow
            } else if gpu.percent > 95 {
                Color::Red
            } else if gpu.percent > 80 {
                Color::Yellow
            } else {
                Color::Green
            };
            let what = if state.mode == Mode::Demo {
                "utilisation"
            } else {
                "memory"
            };
            let gauge = Gauge::default()
                .block(
                    Block::default()
                        .title(format!(
                            "GPU {} {what} | {:.1}/{:.1} GB",
                            gpu.id, gpu.mem_used_gb, gpu.mem_total_gb
                        ))
                        .borders(Borders::ALL),
                )
                .gauge_style(Style::default().fg(color))
                .percent(gpu.percent as u16)
                .label(format!("{}%", gpu.percent));
            f.render_widget(gauge, gpu_chunks[i]);
        }
    } else {
        let msg = Paragraph::new(state.gpu_note())
            .block(Block::default().title(" GPUs ").borders(Borders::ALL));
        f.render_widget(msg, chunks[1]);
    }

    f.render_widget(panel(state.training_lines(), " Training "), chunks[2]);

    let probes_title = if state.mode.invented() {
        " Probe timings (invented) "
    } else {
        " Probe timings "
    };
    f.render_widget(panel(state.probe_lines(), probes_title), chunks[3]);

    // Scheduler phase: only the demo has one. The scheduler does not
    // report to zerneld.
    let mut footer = Vec::new();
    if state.mode == Mode::Demo {
        let phase_color = match state.phase.as_str() {
            "GpuCompute" => Color::Green,
            "DataLoading" => Color::Yellow,
            "NcclCollective" => Color::Cyan,
            "OptimizerStep" => Color::Magenta,
            _ => Color::White,
        };
        footer.push(Span::raw(" Phase: "));
        footer.push(Span::styled(
            state.phase.clone(),
            Style::default()
                .fg(phase_color)
                .add_modifier(Modifier::BOLD),
        ));
        footer.push(Span::raw("  "));
    }
    footer.push(Span::raw(format!(
        " elapsed: {}m   [q] quit  [r] reset",
        state.tick / 6
    )));
    let sched =
        Paragraph::new(vec![Line::from(footer)]).block(Block::default().borders(Borders::ALL));
    f.render_widget(sched, chunks[4]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::telemetry::client::GpuEntry;

    fn snapshot(source: Option<&str>, gpus: &[(&str, u64, u64)]) -> TelemetrySnapshot {
        let json = serde_json::json!({
            "source": source,
            "gpu_utilization": gpus.iter().map(|(key, current, peak)| serde_json::json!({
                "key": key, "current_bytes": current, "peak_bytes": peak,
            })).collect::<Vec<_>>(),
        });
        serde_json::from_value(json).unwrap()
    }

    #[test]
    fn the_label_follows_the_source_the_daemon_states() {
        assert_eq!(Mode::of_source(Some("nvidia-smi")), Mode::Live);
        assert_eq!(Mode::of_source(Some("simulator")), Mode::Simulated);
        assert_eq!(Mode::of_source(Some("none")), Mode::NoGpu);
        // A daemon that does not say is not taken at its word.
        assert_eq!(Mode::of_source(None), Mode::Unlabelled);
        assert_eq!(Mode::of_source(Some("something else")), Mode::Unlabelled);

        // Only real figures may be called live, and invented ones say so.
        for mode in [
            Mode::Connecting,
            Mode::Simulated,
            Mode::NoGpu,
            Mode::Unlabelled,
            Mode::Demo,
        ] {
            assert!(!mode.label().contains("LIVE"), "{mode:?}");
        }
        assert!(Mode::Live.label().contains("LIVE"));
        assert!(Mode::Simulated.label().contains("invented"));
        assert!(Mode::Demo.label().contains("invented"));
    }

    #[test]
    fn simulated_figures_are_shown_as_invented_not_live() {
        let mut state = DashboardState::new_connected();
        let mut snap = snapshot(Some("simulator"), &[("1000:0", 78 << 30, 79 << 30)]);
        snap.cuda_latency_p50_us = 245.0;
        state.apply_snapshot(&snap);
        assert_eq!(state.mode, Mode::Simulated);
        assert!(state.mode.invented());
        assert!(state.probe_lines()[0].contains("p50=245us"));
    }

    #[test]
    fn a_machine_without_a_gpu_shows_no_figures() {
        let mut state = DashboardState::new_connected();
        state.apply_snapshot(&snapshot(Some("none"), &[]));
        assert_eq!(state.mode, Mode::NoGpu);
        assert!(state.gpus.is_empty());
        assert!(state.gpu_note().contains("no NVIDIA driver"));
        let shown = [state.training_lines(), state.probe_lines()]
            .concat()
            .join("\n");
        assert!(!shown.chars().any(|c| c.is_ascii_digit()), "{shown}");
    }

    #[test]
    fn what_is_not_measured_is_not_printed_as_zero() {
        let mut state = DashboardState::new_connected();
        let gib = 1u64 << 30;
        state.apply_snapshot(&snapshot(
            Some("nvidia-smi"),
            &[("0:1", 20 * gib, 80 * gib), ("0:0", 60 * gib, 80 * gib)],
        ));
        assert_eq!(state.mode, Mode::Live);
        // In the order of the GPUs, with memory as the share shown.
        let shown: Vec<(u32, u8)> = state.gpus.iter().map(|g| (g.id, g.percent)).collect();
        assert_eq!(shown, [(0, 75), (1, 25)]);
        assert!((state.gpus[0].mem_total_gb - 80.0).abs() < 0.01);
        assert!(state.probe_lines()[0].starts_with(" Not measured"));
        assert!(state.training_lines()[0].starts_with(" Not shown here"));
        let text = [state.training_lines(), state.probe_lines()]
            .concat()
            .join("\n");
        assert!(
            !text.contains("p50=") && !text.chars().any(|c| c.is_ascii_digit()),
            "{text}"
        );
    }

    #[test]
    fn an_entry_without_a_total_is_left_out() {
        let mut state = DashboardState::new_connected();
        let entry = GpuEntry {
            key: "0:0".into(),
            current_bytes: 5,
            peak_bytes: 0,
        };
        let mut snap = snapshot(Some("nvidia-smi"), &[]);
        snap.gpu_utilization.push(entry);
        state.apply_snapshot(&snap);
        assert!(state.gpus.is_empty());
    }

    #[test]
    fn the_demo_is_labelled_and_only_the_demo_has_training_figures() {
        let mut state = DashboardState::new_demo();
        state.demo_tick();
        assert_eq!(state.mode, Mode::Demo);
        assert!(state.training_lines()[0].contains("loss:"));
        assert!(state.probe_lines()[1].contains("PCIe"));
    }
}
