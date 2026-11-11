// Copyright (C) 2026 Dyber, Inc. — Proprietary

//! Relays zerneld WebSocket telemetry to SSE broadcast for the dashboard.

use futures_util::StreamExt;
use tokio::sync::broadcast;
use tokio_tungstenite::connect_async;
use tracing::{debug, info, warn};

/// Connect to zerneld WebSocket and relay telemetry as SSE-formatted HTML.
pub async fn relay_zerneld_to_sse(url: &str, tx: broadcast::Sender<String>) {
    let mut backoff_ms = 1000u64;

    loop {
        info!(url, "connecting to zerneld...");

        match connect_async(url).await {
            Ok((ws, _)) => {
                info!("connected to zerneld");
                backoff_ms = 1000;

                let (_write, mut read) = ws.split();

                while let Some(msg) = read.next().await {
                    match msg {
                        Ok(tokio_tungstenite::tungstenite::Message::Text(text)) => {
                            if let Ok(data) = serde_json::from_str::<serde_json::Value>(&text) {
                                let html = render_telemetry_html(&data);
                                let _ = tx.send(html);
                            }
                        }
                        Ok(tokio_tungstenite::tungstenite::Message::Close(_)) => {
                            info!("zerneld WebSocket closed");
                            break;
                        }
                        Err(e) => {
                            warn!(error = %e, "WebSocket error");
                            break;
                        }
                        _ => {}
                    }
                }
            }
            Err(e) => {
                debug!(error = %e, backoff_ms, "failed to connect to zerneld");
            }
        }

        tokio::time::sleep(tokio::time::Duration::from_millis(backoff_ms)).await;
        backoff_ms = (backoff_ms * 2).min(30_000);
    }
}

/// Render telemetry JSON as an HTML fragment for htmx SSE swap.
///
/// The page says where the figures come from, as zerneld states it, and
/// shows a figure only if something measured it. Invented figures are
/// shown as invented, and what is not measured is not shown as zero.
fn render_telemetry_html(data: &serde_json::Value) -> String {
    let source = data["source"].as_str();
    let source_note = match source {
        Some("nvidia-smi") => {
            "Read from nvidia-smi on this machine. The bars show GPU memory in use."
        }
        Some("simulator") => {
            "<strong>Simulated.</strong> zerneld was started with --simulate. These figures are invented and do not describe this machine."
        }
        Some("none") => {
            "zerneld found no NVIDIA driver on this machine. There is no GPU telemetry, and none is made up."
        }
        _ => {
            "<strong>Source not stated.</strong> This zerneld does not say where its figures come from, so they are not shown."
        }
    };
    let stated = matches!(source, Some("nvidia-smi") | Some("simulator"));

    let mut gpu_html = String::new();
    if stated {
        let mut gpus: Vec<(u64, u64, u64)> = data["gpu_utilization"]
            .as_array()
            .map(|entries| {
                entries
                    .iter()
                    .enumerate()
                    .filter_map(|(index, gpu)| {
                        // The key is "pid:gpu". Only the number is used.
                        let id = gpu["key"]
                            .as_str()
                            .and_then(|key| key.rsplit(':').next())
                            .and_then(|id| id.parse().ok())
                            .unwrap_or(index as u64);
                        let used = gpu["current_bytes"].as_u64()?;
                        let total = gpu["peak_bytes"].as_u64().filter(|total| *total > 0)?;
                        Some((id, used, total))
                    })
                    .collect()
            })
            .unwrap_or_default();
        gpus.sort();
        for (id, used, total) in gpus {
            let pct = (used as f64 / total as f64 * 100.0).min(100.0) as u32;
            let used_gb = used as f64 / (1024.0 * 1024.0 * 1024.0);
            let total_gb = total as f64 / (1024.0 * 1024.0 * 1024.0);
            // Memory in use: nearly full is the warning.
            let color = if pct > 95 {
                "#ef4444"
            } else if pct > 80 {
                "#eab308"
            } else {
                "#22c55e"
            };
            gpu_html.push_str(&format!(
                r#"<div class="gpu-card">
                    <div class="gpu-label">GPU {id} memory: {used_gb:.1}/{total_gb:.1} GB</div>
                    <div class="gpu-bar-bg"><div class="gpu-bar" style="width:{pct}%;background:{color}"></div></div>
                    <div class="gpu-pct">{pct}%</div>
                </div>"#
            ));
        }
    }

    // zerneld measures no probe timings: its eBPF probes are not built.
    // Only the simulator fills them in.
    let timings = if source == Some("simulator") {
        let figure = |name: &str| data[name].as_f64().unwrap_or(0.0);
        format!(
            r#"<table>
                <tr><td>CUDA launch p50 (invented)</td><td>{:.0} us</td></tr>
                <tr><td>CUDA launch p99 (invented)</td><td>{:.0} us</td></tr>
                <tr><td>NCCL allreduce p50 (invented)</td><td>{:.0} ms</td></tr>
                <tr><td>NCCL allreduce p99 (invented)</td><td>{:.0} ms</td></tr>
                <tr><td>DataLoader wait p50 (invented)</td><td>{:.0} ms</td></tr>
            </table>"#,
            figure("cuda_latency_p50_us"),
            figure("cuda_latency_p99_us"),
            figure("nccl_allreduce_p50_ms"),
            figure("nccl_allreduce_p99_ms"),
            figure("dataloader_wait_p50_ms"),
        )
    } else {
        r#"<p class="muted">Not measured. CUDA, NCCL and DataLoader timings need the eBPF probes, which are not part of this build.</p>"#.to_string()
    };

    format!(
        r#"<div id="gpu-section"><p class="muted">{source_note}</p>{gpu_html}</div>
        <div id="telemetry-section">{timings}</div>"#
    )
}

#[cfg(test)]
mod tests {
    use super::render_telemetry_html;
    use serde_json::json;

    const GIB: u64 = 1 << 30;

    fn gpu(key: &str, used: u64, total: u64) -> serde_json::Value {
        json!({"key": key, "current_bytes": used * GIB, "peak_bytes": total * GIB})
    }

    #[test]
    fn real_figures_are_shown_with_their_source_and_no_timings() {
        let html = render_telemetry_html(&json!({
            "source": "nvidia-smi",
            "gpu_utilization": [gpu("0:1", 20, 80), gpu("0:0", 60, 80)],
        }));
        assert!(html.contains("Read from nvidia-smi on this machine"));
        let first = html.find("GPU 0 memory: 60.0/80.0 GB").expect("GPU 0");
        let second = html.find("GPU 1 memory: 20.0/80.0 GB").expect("GPU 1");
        assert!(first < second);
        assert!(html.contains("Not measured"));
        assert!(!html.contains(" us</td>") && !html.contains("invented"));
    }

    #[test]
    fn simulated_figures_are_called_invented() {
        let html = render_telemetry_html(&json!({
            "source": "simulator",
            "gpu_utilization": [gpu("1000:0", 78, 79)],
            "cuda_latency_p50_us": 245.0,
        }));
        assert!(html.contains("<strong>Simulated.</strong>"));
        assert!(html.contains("CUDA launch p50 (invented)</td><td>245 us"));
    }

    #[test]
    fn no_gpu_and_no_stated_source_show_no_figures() {
        let none = render_telemetry_html(&json!({"source": "none", "gpu_utilization": []}));
        assert!(none.contains("no NVIDIA driver") && !none.contains("gpu-card"));

        // A daemon that does not say where its figures come from: the
        // four GPUs it reports are not shown.
        let unlabelled = render_telemetry_html(&json!({
            "gpu_utilization": [gpu("1000:0", 78, 79), gpu("1000:1", 78, 79)],
            "cuda_latency_p50_us": 245.0,
        }));
        assert!(unlabelled.contains("Source not stated"));
        assert!(!unlabelled.contains("gpu-card") && !unlabelled.contains("245"));
    }

    #[test]
    fn nothing_on_the_page_uses_a_long_dash() {
        let html = render_telemetry_html(&json!({
            "source": "nvidia-smi",
            "gpu_utilization": [gpu("0:0", 1, 2)],
        }));
        assert!(!html.contains("mdash") && !html.contains('\u{2014}'));
    }
}
