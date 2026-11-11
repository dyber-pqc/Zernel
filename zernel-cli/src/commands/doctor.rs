// Copyright (C) 2026 Dyber, Inc. — Proprietary

use anyhow::Result;
use std::process::Command;

struct Check {
    name: &'static str,
    check: fn() -> CheckResult,
}

enum CheckResult {
    Pass(String),
    Warn(String),
    Fail(String),
    Skip(String),
}

/// Diagnose the Zernel environment.
pub async fn run() -> Result<()> {
    println!("Zernel Doctor v{}", env!("CARGO_PKG_VERSION"));
    println!("{}", "=".repeat(50));
    println!();

    let checks: Vec<Check> = vec![
        Check {
            name: "Operating System",
            check: check_os,
        },
        Check {
            name: "Python",
            check: check_python,
        },
        Check {
            name: "NVIDIA Driver",
            check: check_nvidia_driver,
        },
        Check {
            name: "CUDA Toolkit",
            check: check_cuda,
        },
        Check {
            name: "PyTorch",
            check: check_pytorch,
        },
        Check {
            name: "PyTorch CUDA",
            check: check_pytorch_cuda,
        },
        Check {
            name: "Model server",
            check: check_model_server,
        },
        Check {
            name: "Git",
            check: check_git,
        },
        Check {
            name: "zerneld",
            check: check_zerneld,
        },
        Check {
            name: "Zernel DB",
            check: check_zernel_db,
        },
    ];

    let mut pass = 0;
    let mut warn = 0;
    let mut fail = 0;
    let mut skip = 0;

    for check in &checks {
        let result = (check.check)();
        match &result {
            CheckResult::Pass(msg) => {
                println!("  [OK]   {}: {msg}", check.name);
                pass += 1;
            }
            CheckResult::Warn(msg) => {
                println!("  [WARN] {}: {msg}", check.name);
                warn += 1;
            }
            CheckResult::Fail(msg) => {
                println!("  [FAIL] {}: {msg}", check.name);
                fail += 1;
            }
            CheckResult::Skip(msg) => {
                println!("  [SKIP] {}: {msg}", check.name);
                skip += 1;
            }
        }
    }

    println!();
    println!("Results: {pass} passed, {warn} warnings, {fail} failed, {skip} skipped");

    if fail > 0 {
        println!();
        println!("Some checks failed. Fix the issues above before running ML workloads.");
    }

    Ok(())
}

fn run_cmd(cmd: &str, args: &[&str]) -> Option<String> {
    Command::new(cmd)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
}

fn check_os() -> CheckResult {
    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;
    if os == "linux" {
        if let Some(kernel) = run_cmd("uname", &["-r"]) {
            CheckResult::Pass(format!("Linux {kernel} ({arch})"))
        } else {
            CheckResult::Pass(format!("Linux ({arch})"))
        }
    } else {
        CheckResult::Warn(format!(
            "{os} ({arch}). Zernel targets Linux, and some features are unavailable here."
        ))
    }
}

fn check_python() -> CheckResult {
    let found = crate::python::interpreter();
    let program = found.program.to_string_lossy().into_owned();
    match run_cmd(&program, &["--version"]) {
        Some(version) => CheckResult::Pass(format!(
            "{version}, {} ({program})",
            found.source.describe()
        )),
        None => CheckResult::Fail(format!("{program} could not be started")),
    }
}

fn check_nvidia_driver() -> CheckResult {
    use crate::commands::install::Gpu;
    match Gpu::detect() {
        Gpu::Working => {
            let version = run_cmd(
                "nvidia-smi",
                &["--query-gpu=driver_version", "--format=csv,noheader"],
            )
            .and_then(|output| output.lines().next().map(str::to_string));
            match version {
                Some(version) => CheckResult::Pass(format!("driver v{version}")),
                None => CheckResult::Pass("the driver reports a GPU".into()),
            }
        }
        Gpu::NoDriver => CheckResult::Warn(
            "this machine has an NVIDIA GPU, but no driver reports it (nvidia-smi is missing or lists nothing)".into(),
        ),
        Gpu::None => CheckResult::Skip("no NVIDIA GPU on this machine".into()),
    }
}

fn check_cuda() -> CheckResult {
    if let Some(output) = run_cmd("nvcc", &["--version"]) {
        if let Some(line) = output.lines().find(|l| l.contains("release")) {
            CheckResult::Pass(line.trim().to_string())
        } else {
            CheckResult::Pass(output)
        }
    } else {
        CheckResult::Skip(
            "nvcc not found. It is needed only to build CUDA code: PyTorch brings its own CUDA libraries".into(),
        )
    }
}

fn check_pytorch() -> CheckResult {
    let python = crate::python::display();
    match run_cmd(&python, &["-c", "import torch; print(torch.__version__)"]) {
        Some(version) => CheckResult::Pass(format!("PyTorch {version}")),
        None => CheckResult::Warn("not installed. Run: zernel install pytorch".into()),
    }
}

fn check_pytorch_cuda() -> CheckResult {
    let script = "import torch; print(torch.cuda.is_available(), torch.cuda.device_count() if torch.cuda.is_available() else 0)";
    if let Some(output) = run_cmd(&crate::python::display(), &["-c", script]) {
        let parts: Vec<&str> = output.split_whitespace().collect();
        match parts.first().map(|s| s.as_ref()) {
            Some("True") => {
                let gpus = parts.get(1).unwrap_or(&"?");
                CheckResult::Pass(format!("CUDA available, {gpus} GPU(s)"))
            }
            Some("False")
                if crate::commands::install::Gpu::detect()
                    == crate::commands::install::Gpu::None =>
            {
                CheckResult::Skip("no NVIDIA GPU: PyTorch runs on the processor".into())
            }
            Some("False") => CheckResult::Warn(
                "CUDA is not available to PyTorch. With the driver in place: zernel install pytorch --build cuda".into(),
            ),
            _ => CheckResult::Warn(format!("unexpected output: {output}")),
        }
    } else {
        CheckResult::Skip("PyTorch not installed".into())
    }
}

fn check_model_server() -> CheckResult {
    match crate::commands::install::ollama_answering() {
        Some(version) => CheckResult::Pass(format!("Ollama {version} answers on this machine")),
        None => CheckResult::Skip("no Ollama answering. To get one: zernel install ollama".into()),
    }
}

fn check_git() -> CheckResult {
    if let Some(version) = run_cmd("git", &["--version"]) {
        CheckResult::Pass(version)
    } else {
        CheckResult::Warn("git not found: runs will not record the commit they started from".into())
    }
}

/// What answers on zerneld's metrics port. `Err` if nothing does.
fn fetch_metrics(port: u16) -> Result<String, ()> {
    use std::io::{Read, Write};
    let timeout = std::time::Duration::from_millis(800);
    let addr = format!("127.0.0.1:{port}").parse().map_err(|_| ())?;
    let mut stream = std::net::TcpStream::connect_timeout(&addr, timeout).map_err(|_| ())?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    let request = b"GET /metrics HTTP/1.0\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
    let mut answer = Vec::new();
    if stream.write_all(request).is_ok() {
        let _ = stream.take(1 << 20).read_to_end(&mut answer);
    }
    Ok(String::from_utf8_lossy(&answer).into_owned())
}

/// The source zerneld states in its metrics, if it states one.
fn stated_source(metrics: &str) -> Option<&str> {
    metrics.lines().find_map(|line| {
        line.strip_prefix("zernel_telemetry_source{source=\"")?
            .split('"')
            .next()
    })
}

/// A port that is open is not enough: zerneld may be serving invented
/// figures, or nothing, or it may not be zerneld at all.
fn judge_zerneld(port: u16, metrics: Result<&str, ()>) -> CheckResult {
    match metrics.map(stated_source) {
        Err(()) => CheckResult::Warn(
            "not running. It needs the NVIDIA driver, then: sudo systemctl start zerneld".into(),
        ),
        Ok(Some("nvidia-smi")) => CheckResult::Pass(format!(
            "running on port {port}, reading this machine's GPUs from nvidia-smi"
        )),
        Ok(Some("simulator")) => CheckResult::Warn(format!(
            "running on port {port} with INVENTED figures (started with --simulate): nothing it reports describes this machine"
        )),
        Ok(Some("none")) => CheckResult::Warn(format!(
            "running on port {port}, but it found no NVIDIA driver and reports nothing"
        )),
        Ok(_) => CheckResult::Warn(format!(
            "something answers on port {port} without saying where its figures come from: it is not this version of zerneld"
        )),
    }
}

fn check_zerneld() -> CheckResult {
    let port = crate::telemetry::client::metrics_port();
    let metrics = fetch_metrics(port);
    judge_zerneld(port, metrics.as_deref().map_err(|_| ()))
}

fn check_zernel_db() -> CheckResult {
    let db_path = crate::experiments::tracker::experiments_db_path();
    if db_path.exists() {
        CheckResult::Pass(format!("{}", db_path.display()))
    } else {
        CheckResult::Pass(format!("will be created at {}", db_path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEAD: &str = "HTTP/1.0 200 OK\r\ncontent-type: text/plain\r\n\r\n# HELP zernel_telemetry_source x\n# TYPE zernel_telemetry_source gauge\n";

    fn metrics(source: &str) -> String {
        format!("{HEAD}zernel_telemetry_source{{source=\"{source}\"}} 1\n# HELP zernel_gpu_memory_used_bytes x\n")
    }

    #[test]
    fn the_stated_source_is_read_from_the_metrics() {
        assert_eq!(stated_source(&metrics("nvidia-smi")), Some("nvidia-smi"));
        assert_eq!(stated_source(&metrics("none")), Some("none"));
        assert_eq!(stated_source(HEAD), None);
        assert_eq!(stated_source(""), None);
    }

    /// An open port used to be enough for "OK", whatever was behind it.
    #[test]
    fn only_real_figures_pass() {
        assert!(
            matches!(judge_zerneld(9091, Ok(&metrics("nvidia-smi"))), CheckResult::Pass(m) if m.contains("nvidia-smi"))
        );
        assert!(
            matches!(judge_zerneld(9091, Ok(&metrics("simulator"))), CheckResult::Warn(m) if m.contains("INVENTED"))
        );
        assert!(
            matches!(judge_zerneld(9091, Ok(&metrics("none"))), CheckResult::Warn(m) if m.contains("no NVIDIA driver"))
        );
        // Something else on the port, or a zerneld from before the fix.
        assert!(
            matches!(judge_zerneld(9091, Ok("HTTP/1.0 200 OK\r\n\r\nzernel_gpu_memory_used_bytes{pid=\"1000\"} 5\n")), CheckResult::Warn(m) if m.contains("not this version"))
        );
        assert!(
            matches!(judge_zerneld(9091, Err(())), CheckResult::Warn(m) if m.contains("not running") && !m.contains("simulate"))
        );
    }
}
