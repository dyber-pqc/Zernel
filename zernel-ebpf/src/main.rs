// Copyright (C) 2026 Dyber, Inc. — GPL-2.0
//
// zerneld — Zernel eBPF Observability Daemon
//
// Allow dead code: probe consumers and event types are public API
// surface consumed when BPF probes are wired up on Linux.
#![allow(dead_code)]

// Loads eBPF probes, consumes events from ring buffers, aggregates metrics,
// and exposes them via Prometheus endpoint and WebSocket for the CLI IDE.

mod access;
mod aggregation;
mod alerts;
mod consumers;
mod fallback;
mod gpu_watchdog;
mod loader;
mod metrics_server;
mod nccl_priority;
mod power;
mod prefetch;
mod simulator;
mod websocket_server;

use aggregation::{AggregatedMetrics, Source};
use anyhow::Result;
use clap::Parser;
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::sync::RwLock;
use tracing::{info, warn};

#[derive(Parser)]
#[command(name = "zerneld")]
#[command(about = "Zernel GPU telemetry daemon")]
#[command(version)]
struct Args {
    /// Prometheus metrics HTTP port
    #[arg(long, default_value = "9091", env = "ZERNEL_METRICS_PORT")]
    metrics_port: u16,

    /// WebSocket telemetry stream port
    #[arg(long, default_value = "9092", env = "ZERNEL_WS_PORT")]
    ws_port: u16,

    /// Address to listen on. Anything other than 127.0.0.1 or ::1 needs
    /// --token-file, and other machines must then present the token
    #[arg(long, default_value = "127.0.0.1", env = "ZERNEL_LISTEN")]
    listen: std::net::IpAddr,

    /// File whose first line is the token other machines must present
    /// (24 characters or more, not readable by other users)
    #[arg(long, env = "ZERNEL_TOKEN_FILE")]
    token_file: Option<std::path::PathBuf>,

    /// WebSocket push interval in milliseconds
    #[arg(long, default_value = "1000", env = "ZERNEL_PUSH_INTERVAL_MS")]
    push_interval_ms: u64,

    /// Serve invented figures instead of this machine's, for developing
    /// against. Every output is then labelled as simulated
    #[arg(long)]
    simulate: bool,
}

/// Where the figures come from.
///
/// Invented data is served only when it is asked for. A machine without
/// the NVIDIA driver has no GPU telemetry, and the daemon says so: it
/// used to fall back to the simulator there, and a machine with no GPU
/// reported four of them.
///
/// The eBPF probes are not a source. Nothing loads them yet (see
/// `loader.rs`), so they are never the answer here.
fn select_source(simulate: bool, nvidia_smi: bool) -> Source {
    if simulate {
        Source::Simulator
    } else if nvidia_smi {
        Source::NvidiaSmi
    } else {
        Source::None
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(std::env::var("ZERNEL_LOG").unwrap_or_else(|_| "zernel_ebpf=info".into()))
        .init();

    let args = Args::parse();

    info!("zerneld v{}", env!("CARGO_PKG_VERSION"));

    // Refuse to listen beyond this machine without a token, before
    // anything else starts.
    let token = args
        .token_file
        .as_deref()
        .map(access::read_token)
        .transpose()?;
    access::check_listen(args.listen, token.as_deref())?;
    let access = access::Access::new(token);

    let source = select_source(
        args.simulate,
        !args.simulate && fallback::nvidia_smi_available(),
    );
    info!(source = %source, "telemetry source selected");

    // Shared metrics state. It carries the source, so that the metrics
    // endpoint and the stream both say where their figures come from.
    let metrics = Arc::new(RwLock::new(AggregatedMetrics {
        source,
        ..AggregatedMetrics::default()
    }));

    match source {
        Source::NvidiaSmi => {
            // This logs whether the eBPF probes are part of this build.
            // Until something loads them, GPU memory read from nvidia-smi
            // is all there is.
            if let Err(e) = loader::load_all_probes() {
                warn!("BPF probe loading failed: {e}");
            }
            let fb_metrics = Arc::clone(&metrics);
            tokio::spawn(async move {
                fallback::run_fallback(fb_metrics, 1000).await;
            });
        }
        Source::Simulator => {
            warn!("serving INVENTED figures (--simulate). They do not describe this machine, and every output is labelled source=simulator");
            let sim_metrics = Arc::clone(&metrics);
            tokio::spawn(async move {
                simulator::run_simulator(sim_metrics, 500).await;
            });
        }
        Source::None => {
            warn!("no NVIDIA driver found: nvidia-smi is missing or reports no GPU. There is no GPU telemetry to serve, and none is made up. Restart zerneld once the driver is installed");
        }
    }

    // Alerts are about this machine. They are not raised from invented
    // figures, which sit above the threshold all the time.
    if source == Source::NvidiaSmi {
        spawn_alerts(Arc::clone(&metrics));
    }

    // Start servers
    let metrics_srv = metrics_server::MetricsServer::new(
        Arc::clone(&metrics),
        SocketAddr::new(args.listen, args.metrics_port),
        access.clone(),
    );
    let ws_srv = websocket_server::WebSocketServer::new(
        Arc::clone(&metrics),
        SocketAddr::new(args.listen, args.ws_port),
        args.push_interval_ms,
        access,
    );

    info!(
        listen = %args.listen,
        metrics_port = args.metrics_port,
        ws_port = args.ws_port,
        source = %source,
        "zerneld ready"
    );

    tokio::select! {
        res = metrics_srv.serve() => {
            if let Err(e) = res {
                tracing::error!("metrics server error: {e}");
            }
        }
        res = ws_srv.serve() => {
            if let Err(e) = res {
                tracing::error!("WebSocket server error: {e}");
            }
        }
        _ = tokio::signal::ctrl_c() => {
            info!("shutting down");
        }
    }

    Ok(())
}

/// Warn in the log when a GPU's memory is nearly full.
fn spawn_alerts(metrics: Arc<RwLock<AggregatedMetrics>>) {
    let alert_engine = alerts::AlertEngine::new(vec![alerts::AlertRule {
        name: "gpu_oom_warning".into(),
        metric: "gpu_memory_used_pct".into(),
        threshold: 95.0,
        comparison: alerts::Comparison::GreaterThan,
        action: alerts::AlertAction::Log,
    }]);
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(tokio::time::Duration::from_secs(5));
        loop {
            interval.tick().await;
            let m = metrics.read().await;
            for gpu in m.gpu_memory.values() {
                if gpu.peak_bytes > 0 {
                    let used_pct = gpu.current_bytes as f64 / gpu.peak_bytes as f64 * 100.0;
                    alert_engine.evaluate("gpu_memory_used_pct", used_pct);
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invented_data_is_only_served_when_asked_for() {
        // The case that used to report four GPUs on a machine with none.
        assert_eq!(select_source(false, false), Source::None);
        assert_eq!(select_source(false, true), Source::NvidiaSmi);
        assert_eq!(select_source(true, false), Source::Simulator);
        // Asking for the simulator wins over a real GPU, and says so.
        assert_eq!(select_source(true, true), Source::Simulator);
    }
}
