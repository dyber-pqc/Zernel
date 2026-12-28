// Copyright (C) 2026 Dyber, Inc. — GPL-2.0

use crate::access::Access;
use crate::aggregation::AggregatedMetrics;
use anyhow::Result;
use futures_util::{SinkExt, StreamExt};
use std::net::SocketAddr;
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio::sync::RwLock;
use tokio_tungstenite::accept_hdr_async;
use tokio_tungstenite::tungstenite::handshake::server::{ErrorResponse, Request, Response};
use tokio_tungstenite::tungstenite::http::StatusCode;
use tokio_tungstenite::tungstenite::Message;
use tracing::{debug, error, info, warn};

/// WebSocket server for real-time telemetry streaming to `zernel watch`.
pub struct WebSocketServer {
    metrics: Arc<RwLock<AggregatedMetrics>>,
    addr: SocketAddr,
    push_interval_ms: u64,
    access: Access,
}

impl WebSocketServer {
    pub fn new(
        metrics: Arc<RwLock<AggregatedMetrics>>,
        addr: SocketAddr,
        push_interval_ms: u64,
        access: Access,
    ) -> Self {
        Self {
            metrics,
            addr,
            push_interval_ms,
            access,
        }
    }

    pub async fn serve(&self) -> Result<()> {
        let listener = TcpListener::bind(self.addr).await?;
        info!(addr = %self.addr, "WebSocket server listening");

        let metrics = Arc::clone(&self.metrics);
        let interval_ms = self.push_interval_ms;

        loop {
            let (stream, peer) = listener.accept().await?;
            let metrics = Arc::clone(&metrics);
            let access = self.access.clone();
            info!(?peer, "WebSocket client connected");

            tokio::spawn(async move {
                // The token is checked in the handshake, before any figure
                // is sent. The error type is the one tungstenite's
                // callback has to return.
                #[allow(clippy::result_large_err)]
                let check =
                    move |req: &Request, resp: Response| -> Result<Response, ErrorResponse> {
                        let authorization = req
                            .headers()
                            .get("authorization")
                            .and_then(|v| v.to_str().ok());
                        if access.allows(peer, authorization, req.uri().query()) {
                            Ok(resp)
                        } else {
                            let mut refusal = ErrorResponse::new(Some(
                                "a token is needed from another machine".into(),
                            ));
                            *refusal.status_mut() = StatusCode::UNAUTHORIZED;
                            Err(refusal)
                        }
                    };
                match accept_hdr_async(stream, check).await {
                    Ok(ws) => {
                        if let Err(e) = handle_connection(ws, metrics, interval_ms).await {
                            debug!(?peer, error = %e, "WebSocket connection ended");
                        }
                    }
                    Err(e) => {
                        warn!(?peer, error = %e, "WebSocket handshake failed");
                    }
                }
            });
        }
    }
}

async fn handle_connection(
    ws: tokio_tungstenite::WebSocketStream<tokio::net::TcpStream>,
    metrics: Arc<RwLock<AggregatedMetrics>>,
    interval_ms: u64,
) -> Result<()> {
    let (mut write, mut read) = ws.split();
    let mut interval = tokio::time::interval(tokio::time::Duration::from_millis(interval_ms));

    loop {
        tokio::select! {
            _ = interval.tick() => {
                let snapshot = {
                    let m = metrics.read().await;
                    m.to_ws_snapshot()
                };
                let msg = Message::Text(snapshot.to_string().into());
                if write.send(msg).await.is_err() {
                    break;
                }
            }
            msg = read.next() => {
                match msg {
                    Some(Ok(Message::Close(_))) | None => break,
                    Some(Ok(Message::Ping(data))) => {
                        let _ = write.send(Message::Pong(data)).await;
                    }
                    Some(Err(e)) => {
                        error!("WebSocket read error: {e}");
                        break;
                    }
                    _ => {}
                }
            }
        }
    }

    Ok(())
}
