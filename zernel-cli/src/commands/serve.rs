// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! zernel serve: start a model server, and measure one.

use anyhow::{bail, Context, Result};
use clap::Subcommand;
use futures_util::StreamExt;
use std::process::Command;
use std::time::{Duration, Instant};

#[derive(Subcommand)]
pub enum ServeCommands {
    /// Start serving a model
    Start {
        /// Path to model or model name
        model: String,
        /// Inference engine (auto, vllm, trt, onnx)
        #[arg(long, default_value = "auto")]
        engine: String,
        /// Port to serve on
        #[arg(long, default_value = "8080")]
        port: u16,
        /// Number of GPU replicas
        #[arg(long, default_value = "1")]
        replicas: u32,
        /// Quantization (none, int8, int4)
        #[arg(long, default_value = "none")]
        quantize: String,
    },
    /// List running inference servers
    List,
    /// Stop an inference server
    Stop {
        /// Model name or port
        model: String,
    },
    /// Show server logs
    Logs {
        /// Model name
        model: String,
    },
    /// Send chat requests to a server that speaks the OpenAI API and
    /// report how long the replies took
    Benchmark {
        /// Address of the server, with or without /v1. A key, if the
        /// server wants one, is read from ZERNEL_SERVE_API_KEY
        #[arg(default_value = "http://localhost:8080")]
        url: String,
        /// The model to ask. Without it: the first one the server lists
        #[arg(long)]
        model: Option<String>,
        /// How many requests to send
        #[arg(long, default_value = "20")]
        requests: u32,
        /// How many requests are under way at the same time
        #[arg(long, default_value = "1")]
        concurrency: u32,
        /// What to ask
        #[arg(long, default_value = "Write one sentence about the sea.")]
        prompt: String,
        /// The longest reply to allow, in tokens
        #[arg(long, default_value = "64")]
        max_tokens: u32,
        /// Seconds to wait for one reply
        #[arg(long, default_value = "120")]
        timeout: u64,
    },
}

fn detect_engine(model_path: &str) -> &'static str {
    let path = std::path::Path::new(model_path);

    // Check for engine-specific files
    if path.join("config.json").exists() {
        return "vllm"; // HuggingFace model
    }
    if path.extension().map(|e| e == "onnx").unwrap_or(false) {
        return "onnx";
    }
    if path
        .extension()
        .map(|e| e == "engine" || e == "plan")
        .unwrap_or(false)
    {
        return "trt";
    }

    // Default to vLLM (most versatile)
    "vllm"
}

// ------------------------------------------------------------ load test

/// What `serve benchmark` sends.
#[derive(Debug, Clone)]
pub struct LoadOptions {
    /// Address of the server, with or without `/v1`.
    pub url: String,
    pub model: Option<String>,
    pub requests: u32,
    pub concurrency: u32,
    pub prompt: String,
    pub max_tokens: u32,
    pub timeout: Duration,
    pub api_key: Option<String>,
}

/// What came back.
#[derive(Debug)]
pub struct LoadReport {
    pub base: String,
    pub model: String,
    pub sent: u32,
    pub succeeded: u32,
    /// From the first request sent to the last reply read.
    pub wall: Duration,
    /// Of the requests that succeeded, in milliseconds, shortest first.
    pub latencies_ms: Vec<f64>,
    /// Tokens in the replies, when every reply said how many it had.
    pub completion_tokens: Option<u64>,
    pub first_failure: Option<String>,
}

impl LoadReport {
    pub fn failed(&self) -> u32 {
        self.sent - self.succeeded
    }

    pub fn median_ms(&self) -> Option<f64> {
        let n = self.latencies_ms.len();
        if n == 0 {
            None
        } else if n % 2 == 1 {
            Some(self.latencies_ms[n / 2])
        } else {
            Some((self.latencies_ms[n / 2 - 1] + self.latencies_ms[n / 2]) / 2.0)
        }
    }

    /// The value that 95 in 100 replies were at or under.
    pub fn p95_ms(&self) -> Option<f64> {
        percentile(&self.latencies_ms, 95.0)
    }

    pub fn tokens_per_second(&self) -> Option<f64> {
        let tokens = self.completion_tokens?;
        let seconds = self.wall.as_secs_f64();
        (seconds > 0.0).then_some(tokens as f64 / seconds)
    }
}

/// Nearest rank: the smallest value with at least `p` percent of the
/// values at or under it. `sorted` is shortest first.
fn percentile(sorted: &[f64], p: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let rank = (p / 100.0 * sorted.len() as f64).ceil() as usize;
    Some(sorted[rank.clamp(1, sorted.len()) - 1])
}

/// The address without a closing slash and without `/v1`.
fn base_of(url: &str) -> String {
    let trimmed = url.trim().trim_end_matches('/');
    trimmed
        .strip_suffix("/v1")
        .unwrap_or(trimmed)
        .trim_end_matches('/')
        .to_string()
}

/// True for an address on this machine. A proxy cannot reach those.
fn is_local(base: &str) -> bool {
    reqwest::Url::parse(base)
        .ok()
        .and_then(|u| u.host_str().map(str::to_ascii_lowercase))
        .is_some_and(|h| h == "localhost" || h == "127.0.0.1" || h == "[::1]" || h == "::1")
}

/// Why a request did not come back, in words a person can act on.
fn why(error: &reqwest::Error) -> String {
    if error.is_timeout() {
        "no reply in the time allowed".into()
    } else if error.is_connect() {
        "the connection was refused or could not be made".into()
    } else {
        let mut text = error.to_string();
        let mut source = std::error::Error::source(error);
        while let Some(inner) = source {
            text = format!("{text}: {inner}");
            source = inner.source();
        }
        text
    }
}

struct Reply {
    millis: f64,
    tokens: Option<u64>,
}

async fn one_request(
    client: &reqwest::Client,
    endpoint: &str,
    body: &serde_json::Value,
    api_key: Option<&str>,
) -> std::result::Result<Reply, String> {
    let start = Instant::now();
    let mut request = client.post(endpoint).json(body);
    if let Some(key) = api_key {
        request = request.bearer_auth(key);
    }
    let response = request.send().await.map_err(|e| why(&e))?;
    let status = response.status();
    let text = response.text().await.map_err(|e| why(&e))?;
    let millis = start.elapsed().as_secs_f64() * 1000.0;
    if !status.is_success() {
        let said: String = text.chars().take(200).collect();
        return Err(format!("the server answered {status}: {}", said.trim()));
    }
    let json: serde_json::Value =
        serde_json::from_str(&text).map_err(|_| "the reply was not JSON".to_string())?;
    let has_choice = json["choices"].as_array().is_some_and(|c| !c.is_empty());
    if !has_choice {
        return Err("the reply held no answer (no \"choices\")".into());
    }
    Ok(Reply {
        millis,
        tokens: json["usage"]["completion_tokens"].as_u64(),
    })
}

/// Sends the requests and gathers what came back. An error when the
/// server cannot be reached or names no model; requests that fail after
/// that are counted in the report.
pub async fn load_test(options: &LoadOptions) -> Result<LoadReport> {
    if options.requests == 0 {
        bail!("--requests must be at least 1");
    }
    if options.concurrency == 0 {
        bail!("--concurrency must be at least 1");
    }
    let base = base_of(&options.url);
    if reqwest::Url::parse(&base).is_err() {
        bail!(
            "{} is not an address. Give one like http://localhost:8080",
            options.url
        );
    }
    let mut builder = reqwest::Client::builder().timeout(options.timeout);
    if is_local(&base) {
        builder = builder.no_proxy();
    }
    let client = builder
        .build()
        .context("the HTTP client could not be set up")?;
    let api_key = options.api_key.as_deref();

    // Reaching the server and finding the model come first, so that a
    // wrong address is one plain message and not a list of failures.
    let models_url = format!("{base}/v1/models");
    let mut listing = client.get(&models_url);
    if let Some(key) = api_key {
        listing = listing.bearer_auth(key);
    }
    let listed = match listing.send().await {
        Ok(response) => response,
        Err(error) => bail!("No server answered at {base}: {}.", why(&error)),
    };
    let model = match &options.model {
        Some(model) => model.clone(),
        None => {
            if !listed.status().is_success() {
                bail!(
                    "The server at {base} answered {} when asked for its models. Name one with --model.",
                    listed.status()
                );
            }
            let json: serde_json::Value = listed.json().await.unwrap_or_default();
            match json["data"][0]["id"].as_str() {
                Some(id) => id.to_string(),
                None => bail!("The server at {base} lists no models. Name one with --model."),
            }
        }
    };

    let endpoint = format!("{base}/v1/chat/completions");
    let body = serde_json::json!({
        "model": model,
        "messages": [{"role": "user", "content": options.prompt}],
        "max_tokens": options.max_tokens,
        "stream": false,
    });

    let start = Instant::now();
    let replies: Vec<std::result::Result<Reply, String>> =
        futures_util::stream::iter(0..options.requests)
            .map(|_| one_request(&client, &endpoint, &body, api_key))
            .buffer_unordered(options.concurrency as usize)
            .collect()
            .await;
    let wall = start.elapsed();

    let mut latencies_ms = Vec::new();
    let mut tokens = Some(0u64);
    let mut first_failure = None;
    for reply in replies {
        match reply {
            Ok(reply) => {
                latencies_ms.push(reply.millis);
                tokens = match (tokens, reply.tokens) {
                    (Some(sum), Some(n)) => Some(sum + n),
                    _ => None,
                };
            }
            Err(reason) => {
                first_failure.get_or_insert(reason);
            }
        }
    }
    latencies_ms.sort_by(|a, b| a.total_cmp(b));
    let succeeded = latencies_ms.len() as u32;

    Ok(LoadReport {
        base,
        model,
        sent: options.requests,
        succeeded,
        wall,
        completion_tokens: if succeeded > 0 { tokens } else { None },
        latencies_ms,
        first_failure,
    })
}

fn report_text(report: &LoadReport) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "  Succeeded:    {} of {}\n",
        report.succeeded, report.sent
    ));
    if let Some(reason) = &report.first_failure {
        out.push_str(&format!(
            "  Failed:       {}. The first failure: {reason}\n",
            report.failed()
        ));
    }
    out.push_str(&format!(
        "  Total time:   {:.1} s\n",
        report.wall.as_secs_f64()
    ));
    if let (Some(median), Some(p95)) = (report.median_ms(), report.p95_ms()) {
        out.push_str(&format!(
            "  Latency:      median {median:.0} ms, 95th percentile {p95:.0} ms\n"
        ));
        let seconds = report.wall.as_secs_f64();
        if seconds > 0.0 {
            out.push_str(&format!(
                "  Requests/s:   {:.2}\n",
                report.succeeded as f64 / seconds
            ));
        }
        match (report.completion_tokens, report.tokens_per_second()) {
            (Some(tokens), Some(rate)) => out.push_str(&format!(
                "  Tokens/s:     {rate:.1} ({tokens} tokens in the replies, over the total time)\n"
            )),
            _ => out.push_str("  Tokens/s:     the server did not report token counts\n"),
        }
    }
    out
}

pub async fn run(cmd: ServeCommands) -> Result<()> {
    match cmd {
        ServeCommands::Start {
            model,
            engine,
            port,
            replicas,
            quantize,
        } => {
            let selected_engine = if engine == "auto" {
                detect_engine(&model)
            } else {
                engine.as_str()
            };

            println!("Zernel Serve");
            println!("  Model:    {model}");
            println!("  Engine:   {selected_engine}");
            println!("  Port:     {port}");
            println!("  Replicas: {replicas}");
            println!("  Quantize: {quantize}");
            println!();

            match selected_engine {
                "vllm" => {
                    let mut args = vec![
                        "-m".into(),
                        "vllm.entrypoints.openai.api_server".into(),
                        "--model".into(),
                        model.clone(),
                        "--port".into(),
                        port.to_string(),
                    ];

                    if replicas > 1 {
                        args.extend(["--tensor-parallel-size".into(), replicas.to_string()]);
                    }

                    if quantize != "none" {
                        args.extend(["--quantization".into(), quantize]);
                    }

                    println!("Starting vLLM server...");
                    println!("  URL: http://localhost:{port}/v1");
                    println!("  Docs: http://localhost:{port}/docs");
                    println!("  Press Ctrl+C to stop");
                    println!();

                    let status = crate::python::tokio_command()
                        .args(&args)
                        .status()
                        .await
                        .with_context(|| {
                            format!("Python could not be started ({})", crate::python::display())
                        })?;

                    if !status.success() {
                        anyhow::bail!("vLLM exited with code {}", status.code().unwrap_or(-1));
                    }
                }

                "trt" => {
                    println!("Starting TensorRT server...");
                    let status = tokio::process::Command::new("tritonserver")
                        .args([
                            "--model-repository",
                            &model,
                            "--http-port",
                            &port.to_string(),
                        ])
                        .status()
                        .await
                        .with_context(|| "tritonserver not found. Install NVIDIA Triton.")?;
                    let _ = status;
                }

                "onnx" => {
                    println!("Starting ONNX Runtime server...");
                    // The model and the port go in as arguments, not into
                    // the program text.
                    const ONNX_SERVER: &str = "import sys\n\
                         import onnxruntime as ort\n\
                         from fastapi import FastAPI\n\
                         import uvicorn\n\
                         app = FastAPI()\n\
                         session = ort.InferenceSession(sys.argv[1])\n\
                         uvicorn.run(app, host='0.0.0.0', port=int(sys.argv[2]))\n";
                    let status = crate::python::tokio_command()
                        .args(["-c", ONNX_SERVER, &model, &port.to_string()])
                        .status()
                        .await?;
                    let _ = status;
                }

                other => {
                    println!("Unknown engine: {other}");
                    println!("Available: vllm, trt, onnx");
                }
            }
        }

        ServeCommands::List => {
            println!("Running Inference Servers");
            println!("{}", "=".repeat(60));

            // Check common inference ports
            for port in [8080, 8081, 8082, 8000, 5000] {
                let check = std::net::TcpStream::connect_timeout(
                    &format!("127.0.0.1:{port}").parse().expect("valid addr"),
                    std::time::Duration::from_millis(200),
                );
                if check.is_ok() {
                    println!("  :{port} active");
                }
            }
        }

        ServeCommands::Stop { model } => {
            // Try to find the process serving this model
            println!("Stopping server for: {model}");
            let output = Command::new("pkill")
                .args(["-f", &format!("vllm.*{model}")])
                .output();
            match output {
                Ok(o) if o.status.success() => println!("Server stopped."),
                _ => println!("No server found for {model}. Try: zernel serve list"),
            }
        }

        ServeCommands::Logs { model } => {
            println!("Showing logs for model: {model}");
            println!("(inference log streaming coming in future release)");
            println!("For now: journalctl -u zernel-serve-{model} -f");
        }

        ServeCommands::Benchmark {
            url,
            model,
            requests,
            concurrency,
            prompt,
            max_tokens,
            timeout,
        } => {
            let options = LoadOptions {
                url,
                model,
                requests,
                concurrency,
                prompt,
                max_tokens,
                timeout: Duration::from_secs(timeout),
                api_key: std::env::var("ZERNEL_SERVE_API_KEY")
                    .ok()
                    .filter(|k| !k.is_empty()),
            };
            println!("Load test: {}", base_of(&options.url));
            println!(
                "  Requests:     {}, {} at a time, replies of at most {} tokens",
                options.requests, options.concurrency, options.max_tokens
            );
            let report = load_test(&options).await?;
            println!("  Model:        {}", report.model);
            println!();
            print!("{}", report_text(&report));
            if report.succeeded == 0 {
                bail!(
                    "No request succeeded. {}",
                    report.first_failure.as_deref().unwrap_or_default()
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::Arc;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// How the stand-in server answers chat requests.
    #[derive(Clone, Copy)]
    struct StandIn {
        /// Say how many tokens each reply has.
        usage: bool,
        /// Answer every second chat request with an error.
        fail_every_second: bool,
        /// List a model when asked.
        lists_a_model: bool,
    }

    /// A server that speaks just enough of the OpenAI API for the test,
    /// on a free port of this machine. Returns its address and the number
    /// of chat requests it has seen.
    async fn stand_in(how: StandIn) -> (String, Arc<AtomicU32>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = format!("http://{}", listener.local_addr().unwrap());
        let chats = Arc::new(AtomicU32::new(0));
        let seen = chats.clone();
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    return;
                };
                let seen = seen.clone();
                tokio::spawn(async move {
                    let mut data = Vec::new();
                    let mut chunk = [0u8; 4096];
                    // Read the head, then as much body as it announces.
                    let (head_end, length) = loop {
                        let n = socket.read(&mut chunk).await.unwrap_or(0);
                        if n == 0 {
                            return;
                        }
                        data.extend_from_slice(&chunk[..n]);
                        if let Some(at) = data.windows(4).position(|w| w == b"\r\n\r\n") {
                            let head = String::from_utf8_lossy(&data[..at]).to_ascii_lowercase();
                            let length = head
                                .lines()
                                .find_map(|l| l.strip_prefix("content-length:"))
                                .and_then(|v| v.trim().parse::<usize>().ok())
                                .unwrap_or(0);
                            break (at + 4, length);
                        }
                    };
                    while data.len() < head_end + length {
                        let n = socket.read(&mut chunk).await.unwrap_or(0);
                        if n == 0 {
                            break;
                        }
                        data.extend_from_slice(&chunk[..n]);
                    }
                    let head = String::from_utf8_lossy(&data[..head_end]).to_string();
                    let first = head.lines().next().unwrap_or_default().to_string();

                    let (status, body) = if first.starts_with("GET /v1/models") {
                        let body = if how.lists_a_model {
                            r#"{"data":[{"id":"stand-in"}]}"#
                        } else {
                            r#"{"data":[]}"#
                        };
                        ("200 OK", body.to_string())
                    } else if first.starts_with("POST /v1/chat/completions") {
                        let number = seen.fetch_add(1, Ordering::SeqCst) + 1;
                        let asked: serde_json::Value =
                            serde_json::from_slice(&data[head_end..]).unwrap_or_default();
                        if how.fail_every_second && number.is_multiple_of(2) {
                            (
                                "500 Internal Server Error",
                                r#"{"error":"busy"}"#.to_string(),
                            )
                        } else if asked["messages"][0]["content"].as_str().is_none() {
                            ("400 Bad Request", r#"{"error":"no message"}"#.to_string())
                        } else {
                            let mut reply = serde_json::json!({
                                "model": asked["model"],
                                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                            });
                            if how.usage {
                                reply["usage"] = serde_json::json!({"completion_tokens": 7});
                            }
                            ("200 OK", reply.to_string())
                        }
                    } else {
                        ("404 Not Found", "{}".to_string())
                    };
                    let answer = format!(
                        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = socket.write_all(answer.as_bytes()).await;
                    let _ = socket.shutdown().await;
                });
            }
        });
        (address, chats)
    }

    fn options(url: &str) -> LoadOptions {
        LoadOptions {
            url: url.to_string(),
            model: None,
            requests: 6,
            concurrency: 2,
            prompt: "hello".into(),
            max_tokens: 8,
            timeout: Duration::from_secs(10),
            api_key: None,
        }
    }

    const ALL_GOOD: StandIn = StandIn {
        usage: true,
        fail_every_second: false,
        lists_a_model: true,
    };

    #[tokio::test]
    async fn requests_are_sent_and_timed_and_tokens_counted() {
        let (address, chats) = stand_in(ALL_GOOD).await;
        let report = load_test(&options(&address)).await.unwrap();
        assert_eq!(chats.load(Ordering::SeqCst), 6);
        assert_eq!(report.model, "stand-in");
        assert_eq!(report.sent, 6);
        assert_eq!(report.succeeded, 6);
        assert_eq!(report.failed(), 0);
        assert_eq!(report.latencies_ms.len(), 6);
        assert!(report.latencies_ms.windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(report.completion_tokens, Some(42));
        assert!(report.tokens_per_second().unwrap() > 0.0);
        assert!(report.first_failure.is_none());
        let text = report_text(&report);
        assert!(text.contains("Succeeded:    6 of 6"), "{text}");
        assert!(text.contains("42 tokens in the replies"), "{text}");
    }

    #[tokio::test]
    async fn the_address_may_end_in_v1_and_the_model_may_be_named() {
        let (address, _) = stand_in(StandIn {
            lists_a_model: false,
            ..ALL_GOOD
        })
        .await;
        let mut asked = options(&format!("{address}/v1/"));
        asked.model = Some("mine".into());
        let report = load_test(&asked).await.unwrap();
        assert_eq!(report.model, "mine");
        assert_eq!(report.succeeded, 6);
        assert_eq!(report.base, address);
    }

    #[tokio::test]
    async fn without_token_counts_no_rate_is_given() {
        let (address, _) = stand_in(StandIn {
            usage: false,
            ..ALL_GOOD
        })
        .await;
        let report = load_test(&options(&address)).await.unwrap();
        assert_eq!(report.succeeded, 6);
        assert_eq!(report.completion_tokens, None);
        assert_eq!(report.tokens_per_second(), None);
        assert!(report_text(&report).contains("did not report token counts"));
    }

    #[tokio::test]
    async fn failed_requests_are_counted_and_the_first_reason_kept() {
        let (address, _) = stand_in(StandIn {
            fail_every_second: true,
            ..ALL_GOOD
        })
        .await;
        let mut asked = options(&address);
        asked.concurrency = 1;
        let report = load_test(&asked).await.unwrap();
        assert_eq!(report.succeeded, 3);
        assert_eq!(report.failed(), 3);
        let reason = report.first_failure.clone().unwrap();
        assert!(reason.contains("500"), "{reason}");
        assert!(report_text(&report).contains("Failed:       3."));
    }

    #[tokio::test]
    async fn a_server_that_lists_no_model_asks_for_one() {
        let (address, chats) = stand_in(StandIn {
            lists_a_model: false,
            ..ALL_GOOD
        })
        .await;
        let error = load_test(&options(&address)).await.unwrap_err().to_string();
        assert!(error.contains("lists no models"), "{error}");
        assert!(error.contains("--model"), "{error}");
        assert_eq!(chats.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn no_server_is_one_plain_message() {
        // A port that was free a moment ago, with nothing listening now.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = format!("http://{}", listener.local_addr().unwrap());
        drop(listener);
        let error = load_test(&options(&address)).await.unwrap_err().to_string();
        assert!(
            error.starts_with("No server answered at http://127.0.0.1:"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn nonsense_is_refused_before_anything_is_sent() {
        let mut asked = options("not an address");
        assert!(load_test(&asked)
            .await
            .unwrap_err()
            .to_string()
            .contains("is not an address"));
        asked = options("http://127.0.0.1:9");
        asked.requests = 0;
        assert!(load_test(&asked)
            .await
            .unwrap_err()
            .to_string()
            .contains("--requests"));
        asked.requests = 1;
        asked.concurrency = 0;
        assert!(load_test(&asked)
            .await
            .unwrap_err()
            .to_string()
            .contains("--concurrency"));
    }

    #[test]
    fn the_median_and_the_95th_percentile() {
        let report = |values: &[f64]| LoadReport {
            base: String::new(),
            model: String::new(),
            sent: values.len() as u32,
            succeeded: values.len() as u32,
            wall: Duration::from_secs(2),
            latencies_ms: values.to_vec(),
            completion_tokens: Some(100),
            first_failure: None,
        };
        assert_eq!(report(&[]).median_ms(), None);
        assert_eq!(report(&[]).p95_ms(), None);
        assert_eq!(report(&[5.0]).median_ms(), Some(5.0));
        assert_eq!(report(&[5.0]).p95_ms(), Some(5.0));
        assert_eq!(report(&[1.0, 2.0, 3.0, 4.0]).median_ms(), Some(2.5));
        let twenty: Vec<f64> = (1..=20).map(f64::from).collect();
        assert_eq!(report(&twenty).p95_ms(), Some(19.0));
        let hundred: Vec<f64> = (1..=100).map(f64::from).collect();
        assert_eq!(report(&hundred).p95_ms(), Some(95.0));
        assert_eq!(report(&hundred).median_ms(), Some(50.5));
        assert_eq!(report(&[1.0]).tokens_per_second(), Some(50.0));
    }

    #[test]
    fn addresses_are_brought_to_one_form() {
        assert_eq!(base_of("http://localhost:8080"), "http://localhost:8080");
        assert_eq!(base_of("http://localhost:8080/"), "http://localhost:8080");
        assert_eq!(base_of("http://localhost:8080/v1"), "http://localhost:8080");
        assert_eq!(base_of(" http://h:1/v1/ "), "http://h:1");
        assert!(is_local("http://localhost:8080"));
        assert!(is_local("http://127.0.0.1:11434"));
        assert!(is_local("http://[::1]:8000"));
        assert!(!is_local("https://models.example.org"));
    }
}
