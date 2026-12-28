// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! zernel debug: questions to ask when training goes wrong.
//!
//! What needs PyTorch is asked by `zernel-cli/python/debug.py`, which is
//! part of the program as it is written there.

use anyhow::{Context, Result};
use clap::Subcommand;
use std::process::Command;

const DEBUG_PY: &str = include_str!("../../python/debug.py");

#[derive(Subcommand)]
pub enum DebugCommands {
    /// Analyze why training is slow
    WhySlow,
    /// Free and used memory of every GPU, and ways to need less of it
    Oom,
    /// Run a script with PyTorch's anomaly detection, which names the
    /// operation that produced a NaN
    Nan {
        /// Training script to run
        script: String,
        /// Arguments for the script
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Detect NCCL deadlocks / straggler ranks
    Hang,
    /// What a checkpoint file holds: entries, shapes, kinds, size
    Checkpoint {
        /// Path to checkpoint file
        path: String,
    },
    /// Run a script with enhanced tracing
    Trace {
        /// Script to trace
        script: String,
        #[arg(trailing_var_arg = true)]
        args: Vec<String>,
    },
}

pub async fn run(cmd: DebugCommands) -> Result<()> {
    match cmd {
        DebugCommands::WhySlow => {
            println!("Zernel Performance Diagnosis");
            println!("{}", "=".repeat(60));
            println!();

            // Check GPU utilization
            println!("[1/4] GPU Utilization...");
            if let Ok(output) = Command::new("nvidia-smi")
                .args([
                    "--query-gpu=index,utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ])
                .output()
            {
                let data = String::from_utf8_lossy(&output.stdout);
                for line in data.lines() {
                    let f: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
                    if f.len() >= 4 {
                        let util: u32 = f[1].parse().unwrap_or(0);
                        let diagnosis = if util < 30 {
                            "LOW, likely a data loading bottleneck"
                        } else if util < 70 {
                            "MEDIUM, possibly a data pipeline or CPU bottleneck"
                        } else {
                            "GOOD, the GPU is well used"
                        };
                        println!("  GPU {}: {}%: {}", f[0], util, diagnosis);
                    }
                }
            } else {
                println!("  nvidia-smi not available");
            }
            println!();

            // Check CPU
            println!("[2/4] CPU Utilization...");
            #[cfg(target_os = "linux")]
            {
                if let Ok(content) = std::fs::read_to_string("/proc/loadavg") {
                    let parts: Vec<&str> = content.split_whitespace().collect();
                    if let Some(load) = parts.first() {
                        let cores = std::thread::available_parallelism()
                            .map(|n| n.get())
                            .unwrap_or(1);
                        let load_val: f64 = load.parse().unwrap_or(0.0);
                        let pct = (load_val / cores as f64 * 100.0) as u32;
                        let diagnosis = if pct > 90 {
                            "HIGH, the CPU may be the bottleneck (data preprocessing?)"
                        } else {
                            "OK"
                        };
                        println!("  Load: {load} ({cores} cores, {pct}% utilized): {diagnosis}");
                    }
                }
            }
            #[cfg(not(target_os = "linux"))]
            println!("  (CPU check requires Linux)");
            println!();

            // Check memory
            println!("[3/4] System Memory...");
            #[cfg(target_os = "linux")]
            {
                if let Ok(content) = std::fs::read_to_string("/proc/meminfo") {
                    let mut total = 0u64;
                    let mut available = 0u64;
                    for line in content.lines() {
                        if line.starts_with("MemTotal:") {
                            total = line
                                .split_whitespace()
                                .nth(1)
                                .and_then(|s| s.parse().ok())
                                .unwrap_or(0);
                        }
                        if line.starts_with("MemAvailable:") {
                            available = line
                                .split_whitespace()
                                .nth(1)
                                .and_then(|s| s.parse().ok())
                                .unwrap_or(0);
                        }
                    }
                    let used_pct =
                        ((total - available) * 100).checked_div(total).unwrap_or(0) as u32;
                    let diagnosis = if used_pct > 90 {
                        "HIGH, may cause swapping or out-of-memory kills"
                    } else {
                        "OK"
                    };
                    println!(
                        "  {used_pct}% used ({} / {} GB): {diagnosis}",
                        (total - available) / 1048576,
                        total / 1048576
                    );
                }
            }
            #[cfg(not(target_os = "linux"))]
            println!("  (memory check requires Linux)");
            println!();

            // Check I/O
            println!("[4/4] Recommendations");
            println!("  - If GPU util < 50%: increase DataLoader num_workers, use pin_memory=True");
            println!(
                "  - If GPU memory near limit: reduce batch size or use gradient checkpointing"
            );
            println!("  - If CPU is bottleneck: move preprocessing to GPU or use faster storage");
            println!(
                "  - Run: zernel bench dataloader <folder>   to measure reading through a DataLoader"
            );
            println!("  - Run: zernel gpu top   to watch GPU use as it happens");
        }

        DebugCommands::Oom => {
            println!("GPU memory");
            println!("{}", "=".repeat(60));
            super::bench::run_torch_program(DEBUG_PY, &["oom"])?;
            println!();
            println!("Ways to need less GPU memory:");
            println!("  1. A smaller batch size");
            println!("  2. Mixed precision (torch.autocast)");
            println!("  3. Gradient checkpointing, where the model offers it");
            println!("  4. Loading the model in a smaller number type, such as bfloat16");
            println!(
                "  5. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True, against fragmentation"
            );
        }

        DebugCommands::Nan { script, args } => {
            if !std::path::Path::new(&script).is_file() {
                anyhow::bail!("script not found: {script}");
            }
            println!("Running {script} with PyTorch's anomaly detection. This is slow.");
            let mut all = vec!["nan", script.as_str()];
            all.extend(args.iter().map(String::as_str));
            println!("If a NaN appears, the error that stops the script names the operation.");
            println!();
            super::bench::run_torch_program(DEBUG_PY, &all)?;
        }

        DebugCommands::Hang => {
            println!("NCCL Hang Detector");
            println!();
            println!("Set these environment variables before training:");
            println!("  export NCCL_DEBUG=INFO");
            println!("  export NCCL_DEBUG_SUBSYS=ALL");
            println!("  export TORCH_DISTRIBUTED_DEBUG=DETAIL");
            println!("  export NCCL_ASYNC_ERROR_HANDLING=1");
            println!("  export NCCL_TIMEOUT=300  # 5 min timeout");
            println!();
            println!("Then run: zernel run train.py");
            println!("If it hangs, check which rank is stuck in the NCCL logs.");
        }

        DebugCommands::Checkpoint { path } => {
            if !std::path::Path::new(&path).is_file() {
                anyhow::bail!("checkpoint not found: {path}");
            }
            println!("Checkpoint: {path}");
            super::bench::run_torch_program(DEBUG_PY, &["checkpoint", &path])?;
        }

        DebugCommands::Trace { script, args } => {
            println!("Running {script} with enhanced tracing...");
            let mut cmd = crate::python::command();
            cmd.args(["-u", &script]);
            cmd.args(&args);
            cmd.env("CUDA_LAUNCH_BLOCKING", "1");
            cmd.env("TORCH_SHOW_CPP_STACKTRACES", "1");
            let status = cmd.status().with_context(|| {
                format!("Python could not be started ({})", crate::python::display())
            })?;
            if !status.success() {
                anyhow::bail!(
                    "The script ended with exit code {}.",
                    status.code().unwrap_or(-1)
                );
            }
        }
    }
    Ok(())
}
