// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! zernel bench: measurements of this machine with PyTorch.
//!
//! The measuring is done by `zernel-cli/python/bench.py`, which is part of
//! the program as it is written there. Every figure it prints is measured
//! on the device it names; on a machine without an NVIDIA GPU that device
//! is the processor, and the tests that only make sense on a GPU say so
//! and fail.

use anyhow::{bail, Context, Result};
use clap::Subcommand;

const BENCH_PY: &str = include_str!("../../python/bench.py");

/// What Zernel's PyTorch programs answer when something they need is
/// missing (see the top of each file in `zernel-cli/python/`).
const EXIT_NO_TORCH: i32 = 3;
const EXIT_NO_GPU: i32 = 4;
const EXIT_NO_TORCHVISION: i32 = 5;

#[derive(Subcommand)]
pub enum BenchCommands {
    /// The four tests, about five seconds each, on the GPU or the processor
    All,
    /// The four tests, about one second each
    Quick,
    /// Matrix multiply at four sizes (needs an NVIDIA GPU)
    Gpu,
    /// DataLoader throughput by number of workers
    Dataloader {
        /// A folder whose files are read through the DataLoader. Without
        /// it, samples held in memory are used
        path: Option<String>,
        /// A number of workers to try besides 0, 1, 2 and 4
        #[arg(long, default_value = "4")]
        workers: u32,
    },
    /// Time to get GPU memory from the driver (needs an NVIDIA GPU)
    Memory,
    /// Training steps of a torchvision model on made-up images
    E2e {
        /// A model torchvision knows, with untrained weights
        #[arg(long, default_value = "resnet50")]
        model: String,
        /// Number of training steps to time
        #[arg(long, default_value = "100")]
        iterations: u32,
        /// Images per step
        #[arg(long, default_value = "32")]
        batch: u32,
    },
    /// Generate benchmark report
    Report,
}

/// Starts one of Zernel's PyTorch programs, lets its output through, and
/// turns what it says it lacks into a message. A program that did not do
/// its work is an error.
pub(crate) fn run_torch_program(script: &str, args: &[&str]) -> Result<()> {
    let python = crate::python::display();
    let status = crate::python::run_script(script, args)
        .with_context(|| format!("Python could not be started ({python})"))?;
    match status.code() {
        Some(0) => Ok(()),
        Some(EXIT_NO_TORCH) => bail!("{}", missing_message("PyTorch", &python)),
        Some(EXIT_NO_TORCHVISION) => bail!("{}", missing_message("torchvision", &python)),
        Some(EXIT_NO_GPU) => bail!(
            "This needs an NVIDIA GPU that PyTorch can use, and PyTorch finds none on this machine."
        ),
        Some(code) => bail!("It ended with an error (exit code {code})."),
        None => bail!("It was stopped by a signal."),
    }
}

fn missing_message(what: &str, python: &str) -> String {
    format!("{what} is not installed for the Python that Zernel starts ({python}). Run: zernel install pytorch")
}

pub async fn run(cmd: BenchCommands) -> Result<()> {
    match cmd {
        BenchCommands::All => {
            println!("Zernel benchmark");
            println!("{}", "=".repeat(60));
            run_torch_program(BENCH_PY, &["suite"])
        }

        BenchCommands::Quick => {
            println!("Zernel benchmark (quick)");
            println!("{}", "=".repeat(60));
            run_torch_program(BENCH_PY, &["suite", "--quick"])
        }

        BenchCommands::Gpu => {
            println!("GPU matrix multiply");
            println!("{}", "=".repeat(60));
            run_torch_program(BENCH_PY, &["gpu"])
        }

        BenchCommands::Dataloader { path, workers } => {
            println!("DataLoader throughput");
            println!("{}", "=".repeat(60));
            let workers = workers.to_string();
            let mut args = vec!["dataloader", "--workers", &workers];
            if let Some(path) = &path {
                args.extend(["--path", path]);
            }
            run_torch_program(BENCH_PY, &args)
        }

        BenchCommands::Memory => {
            println!("GPU memory allocation");
            println!("{}", "=".repeat(60));
            run_torch_program(BENCH_PY, &["memory"])
        }

        BenchCommands::E2e {
            model,
            iterations,
            batch,
        } => {
            println!("Training steps of {model}");
            println!("{}", "=".repeat(60));
            let iterations = iterations.to_string();
            let batch = batch.to_string();
            run_torch_program(
                BENCH_PY,
                &[
                    "e2e",
                    "--model",
                    &model,
                    "--iterations",
                    &iterations,
                    "--batch",
                    &batch,
                ],
            )
        }

        BenchCommands::Report => {
            println!("Run: zernel bench all > benchmark-report.txt");
            println!("Full HTML report generation coming in a future release.");
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::process::Command;

    fn python3() -> Option<&'static str> {
        ["python3", "python"].into_iter().find(|p| {
            Command::new(p)
                .arg("--version")
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false)
        })
    }

    /// Every Python program that is part of Zernel compiles. A program
    /// that does not is refused before its first line, on any machine.
    #[test]
    fn every_python_program_compiles() {
        let Some(python) = python3() else {
            eprintln!("skipped: no python3 on this machine to compile the programs with");
            return;
        };
        let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("python");
        let out = tempfile::tempdir().unwrap();
        let mut checked = 0;
        for entry in std::fs::read_dir(&folder).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|e| e.to_str()) != Some("py") {
                continue;
            }
            let compiled = out.path().join(format!("{checked}.pyc"));
            let result = Command::new(python)
                .args([
                    "-c",
                    "import py_compile, sys; py_compile.compile(sys.argv[1], cfile=sys.argv[2], doraise=True)",
                ])
                .arg(&path)
                .arg(&compiled)
                .output()
                .unwrap();
            assert!(
                result.status.success(),
                "{} does not compile:\n{}",
                path.display(),
                String::from_utf8_lossy(&result.stderr)
            );
            checked += 1;
        }
        assert!(checked >= 3, "found only {checked} programs in {folder:?}");
    }

    /// The programs go to Python whole, as one argument. Nothing is pasted
    /// into them: no braces left over from a format string.
    #[test]
    fn the_programs_take_their_values_as_arguments() {
        for program in [
            BENCH_PY,
            include_str!("../../python/debug.py"),
            include_str!("../../python/profile_run.py"),
        ] {
            assert!(program.contains("sys.argv") || program.contains("argparse"));
            assert!(!program.contains("{{"), "a format string was left in");
        }
    }

    #[test]
    fn what_is_missing_is_named_with_the_way_to_get_it() {
        let message = missing_message("PyTorch", "/usr/bin/python3");
        assert!(message.starts_with("PyTorch is not installed"));
        assert!(message.contains("/usr/bin/python3"));
        assert!(message.ends_with("Run: zernel install pytorch"));
    }
}
