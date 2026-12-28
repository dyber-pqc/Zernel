// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! zernel profile: where the time of a training script goes.
//!
//! `run` puts the script under PyTorch's profiler
//! (`zernel-cli/python/profile_run.py`, part of the program as it is
//! written there). `timeline` samples `nvidia-smi`, and `cuda` hands the
//! script to NVIDIA Nsight Systems.

use anyhow::{Context, Result};
use clap::Subcommand;
use std::path::{Path, PathBuf};
use std::process::Command;

const PROFILE_RUN_PY: &str = include_str!("../../python/profile_run.py");

#[derive(Subcommand)]
pub enum ProfileCommands {
    /// Run a script from start to end under PyTorch's profiler
    Run {
        /// Training script. The whole run is profiled, so give it a short one
        script: String,
        /// Where to save the trace. Without it: ~/.zernel/profiles
        #[arg(long)]
        trace: Option<PathBuf>,
        /// Arguments for the script
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Show GPU utilization timeline
    Timeline {
        /// Duration in seconds
        #[arg(long, default_value = "30")]
        duration: u32,
    },
    /// Profile CUDA operations with NVIDIA Nsight Systems (nsys)
    Cuda {
        /// Training script
        script: String,
    },
}

/// A new file under `~/.zernel/profiles` named after the script and the
/// time. Not in the shared temporary folder: a fixed name there can be
/// taken by another user of the machine.
fn profile_file(script: &str, ending: &str) -> Result<PathBuf> {
    let folder = dirs::home_dir()
        .context("this user has no home folder to keep profiles in")?
        .join(".zernel")
        .join("profiles");
    std::fs::create_dir_all(&folder)
        .with_context(|| format!("cannot create {}", folder.display()))?;
    Ok(folder.join(profile_name(
        script,
        chrono::Local::now().format("%Y%m%d-%H%M%S"),
        ending,
    )))
}

fn profile_name(script: &str, time: impl std::fmt::Display, ending: &str) -> String {
    let stem: String = Path::new(script)
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "script".into())
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    format!("{stem}-{time}{ending}")
}

pub async fn run(cmd: ProfileCommands) -> Result<()> {
    match cmd {
        ProfileCommands::Run {
            script,
            trace,
            args,
        } => {
            if !Path::new(&script).is_file() {
                anyhow::bail!("script not found: {script}");
            }
            let trace = match trace {
                Some(path) => path,
                None => profile_file(&script, ".trace.json")?,
            };
            let trace = trace.to_string_lossy().into_owned();

            println!("Zernel Training Profiler");
            println!("{}", "=".repeat(60));
            println!("  Script: {script}");
            println!("  The whole run is profiled, which slows it down.");
            println!();

            let mut all = vec![trace.as_str(), script.as_str()];
            all.extend(args.iter().map(String::as_str));
            super::bench::run_torch_program(PROFILE_RUN_PY, &all)?;
        }

        ProfileCommands::Timeline { duration } => {
            println!("GPU Utilization Timeline ({duration}s)");
            println!("{}", "=".repeat(60));
            println!();

            let start = std::time::Instant::now();
            let mut samples = Vec::new();

            while start.elapsed().as_secs() < duration as u64 {
                let output = Command::new("nvidia-smi")
                    .args([
                        "--query-gpu=utilization.gpu,memory.used,power.draw",
                        "--format=csv,noheader,nounits",
                    ])
                    .output();

                if let Ok(o) = output {
                    let stdout = String::from_utf8_lossy(&o.stdout);
                    if let Some(line) = stdout.lines().next() {
                        let f: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
                        if f.len() >= 3 {
                            let util: u32 = f[0].parse().unwrap_or(0);
                            let elapsed = start.elapsed().as_secs();
                            let bar_len = (util as usize * 40) / 100;
                            let bar =
                                format!("{}{}", "#".repeat(bar_len), " ".repeat(40 - bar_len));
                            println!(
                                "  {:>3}s [{bar}] {:>3}% {:>5}MB {:>5}W",
                                elapsed, util, f[1], f[2]
                            );
                            samples.push(util);
                        }
                    }
                }

                tokio::time::sleep(tokio::time::Duration::from_secs(1)).await;
            }

            if !samples.is_empty() {
                let avg: u32 = samples.iter().sum::<u32>() / samples.len() as u32;
                let max = samples.iter().max().unwrap_or(&0);
                let min = samples.iter().min().unwrap_or(&0);
                println!();
                println!("Summary: avg={avg}% min={min}% max={max}%");

                if avg < 50 {
                    println!("  The GPU is little used. Run: zernel debug why-slow");
                }
            }
        }

        ProfileCommands::Cuda { script } => {
            if !Path::new(&script).is_file() {
                anyhow::bail!("script not found: {script}");
            }
            let found = Command::new("nsys").arg("--version").output();
            if !matches!(found, Ok(ref o) if o.status.success()) {
                anyhow::bail!(
                    "NVIDIA Nsight Systems (nsys) is not installed, and this command only runs it. \
                     For a profile from PyTorch itself, run: zernel profile run {script}"
                );
            }

            println!("CUDA Operation Profile: {script}");
            println!("{}", "=".repeat(60));
            println!();
            println!("Running with NVIDIA Nsight Systems...");

            let output = profile_file(&script, "")?;
            let status = tokio::process::Command::new("nsys")
                .args(["profile", "--stats=true"])
                .arg(format!("--output={}", output.display()))
                .arg(crate::python::interpreter().program)
                .arg(&script)
                .status()
                .await
                .context("nsys could not be started")?;
            if !status.success() {
                anyhow::bail!("nsys ended with exit code {}.", status.code().unwrap_or(-1));
            }
            println!("Profile saved to: {}.nsys-rep", output.display());
            println!("View with: nsys-ui {}.nsys-rep", output.display());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_profile_is_named_after_its_script_and_the_time() {
        assert_eq!(
            profile_name("runs/train model.py", "20261111-120000", ".trace.json"),
            "train_model-20261111-120000.trace.json"
        );
        assert_eq!(profile_name("", "t", ""), "script-t");
    }
}
