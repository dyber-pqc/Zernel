// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! zernel install: ML tools for this user.
//!
//! Python tools go into one environment of the user, `~/.zernel/ml-env`
//! (see `crate::python`), which `zernel run` and the notebooks then use.
//! Nothing here needs root, and nothing is installed into the Python of
//! the system. Where a tool has one build for the processor and one for
//! NVIDIA GPUs, the build is chosen by what this machine reports.
//!
//! Ollama, the one tool that is not Python, is fetched as its project
//! publishes it, checked against the checksum named below, unpacked under
//! `~/.zernel/tools` and run as a service of the user.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use clap::{Args, ValueEnum};
use serde::{Deserialize, Serialize};

use crate::python::{self, Source};

const PROBE: &str = include_str!("install_probe.py");

/// The package index of the PyTorch project that holds the builds without
/// CUDA. The default index holds the CUDA build, several gigabytes of
/// which are of no use on a machine without an NVIDIA GPU.
const PYTORCH_CPU_INDEX: &str = "https://download.pytorch.org/whl/cpu";

/// The Ollama release that `zernel install ollama` fetches, and the
/// SHA-256 of its archive for x86-64 Linux as the project published it.
/// A download that does not match is thrown away. Moving to a newer
/// release means changing both.
const OLLAMA_VERSION: &str = "0.40.16";
const OLLAMA_SHA256: &str = "87bfafb2acbc89b2e6a1be0a9043de6aa75fb450696f86bc426e65fc448f788d";
const OLLAMA_PORT: u16 = 11434;
const OLLAMA_UNIT: &str = "zernel-ollama.service";

#[derive(Args)]
pub struct InstallArgs {
    /// Tools to install, by the names `--list` shows. `pip` followed by
    /// package names installs any other Python package into the same
    /// environment
    pub tools: Vec<String>,
    /// List the tools and whether each is installed
    #[arg(long)]
    pub list: bool,
    /// With --list: one JSON object on one line
    #[arg(long)]
    pub json: bool,
    /// Which build to take where a tool has two. Without this, the build
    /// for NVIDIA GPUs is taken when the driver reports a GPU
    #[arg(long, value_enum)]
    pub build: Option<Build>,
    /// Remove the named tools instead of installing them
    #[arg(long)]
    pub remove: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Build {
    /// The build that runs on the processor
    Cpu,
    /// The build that uses an NVIDIA GPU through CUDA
    Cuda,
}

struct Tool {
    name: &'static str,
    /// Other names the tool is known by.
    aliases: &'static [&'static str],
    summary: &'static str,
    kind: Kind,
}

enum Kind {
    Python(PythonTool),
    Ollama,
}

struct PythonTool {
    /// What `pip install` is given for the processor build.
    cpu: &'static [&'static str],
    /// The same for the build that uses an NVIDIA GPU, where it differs.
    cuda: Option<&'static [&'static str]>,
    /// Modules that must all be there for the tool to count as installed.
    modules: &'static [&'static str],
    /// Distributions to read the version from: the first one found.
    dists: &'static [&'static str],
    /// Tools that are installed first, with the same build.
    needs: &'static [&'static str],
    /// Of use only with an NVIDIA GPU.
    gpu_only: bool,
}

const fn python(
    cpu: &'static [&'static str],
    modules: &'static [&'static str],
    dists: &'static [&'static str],
) -> PythonTool {
    PythonTool {
        cpu,
        cuda: None,
        modules,
        dists,
        needs: &[],
        gpu_only: false,
    }
}

/// The tools, in the order they are listed.
static TOOLS: &[Tool] = &[
    Tool {
        name: "pytorch",
        aliases: &["torch"],
        summary: "PyTorch with torchvision and torchaudio",
        kind: Kind::Python(PythonTool {
            cpu: &[
                "torch",
                "torchvision",
                "torchaudio",
                "--index-url",
                PYTORCH_CPU_INDEX,
            ],
            cuda: Some(&["torch", "torchvision", "torchaudio"]),
            modules: &["torch", "torchvision", "torchaudio"],
            dists: &["torch"],
            needs: &[],
            gpu_only: false,
        }),
    },
    Tool {
        name: "jax",
        aliases: &[],
        summary: "JAX",
        kind: Kind::Python(PythonTool {
            cpu: &["jax"],
            cuda: Some(&["jax[cuda12]"]),
            modules: &["jax"],
            dists: &["jax"],
            needs: &[],
            gpu_only: false,
        }),
    },
    Tool {
        name: "tensorflow",
        aliases: &[],
        summary: "TensorFlow",
        kind: Kind::Python(PythonTool {
            cpu: &["tensorflow"],
            cuda: Some(&["tensorflow[and-cuda]"]),
            modules: &["tensorflow"],
            dists: &["tensorflow"],
            needs: &[],
            gpu_only: false,
        }),
    },
    Tool {
        name: "transformers",
        aliases: &[],
        summary: "Hugging Face Transformers, Datasets and Accelerate",
        kind: Kind::Python(PythonTool {
            cpu: &["transformers", "datasets", "accelerate"],
            cuda: None,
            modules: &["transformers", "datasets", "accelerate"],
            dists: &["transformers"],
            needs: &["pytorch"],
            gpu_only: false,
        }),
    },
    Tool {
        name: "peft",
        aliases: &[],
        summary: "PEFT and TRL, for fine-tuning with adapters such as LoRA",
        kind: Kind::Python(PythonTool {
            cpu: &["peft", "trl"],
            cuda: None,
            modules: &["peft", "trl"],
            dists: &["peft"],
            needs: &["pytorch"],
            gpu_only: false,
        }),
    },
    Tool {
        name: "sklearn",
        aliases: &["scikit-learn"],
        summary: "scikit-learn",
        kind: Kind::Python(python(&["scikit-learn"], &["sklearn"], &["scikit-learn"])),
    },
    Tool {
        name: "pandas",
        aliases: &[],
        summary: "pandas, Polars and PyArrow",
        kind: Kind::Python(python(
            &["pandas", "polars", "pyarrow"],
            &["pandas", "polars", "pyarrow"],
            &["pandas"],
        )),
    },
    Tool {
        name: "matplotlib",
        aliases: &["plotting"],
        summary: "Matplotlib, seaborn and Plotly",
        kind: Kind::Python(python(
            &["matplotlib", "seaborn", "plotly"],
            &["matplotlib", "seaborn", "plotly"],
            &["matplotlib"],
        )),
    },
    Tool {
        name: "jupyter",
        aliases: &["jupyterlab"],
        summary: "JupyterLab and its widgets",
        kind: Kind::Python(python(
            &["jupyterlab", "ipywidgets"],
            &["jupyterlab", "ipywidgets"],
            &["jupyterlab"],
        )),
    },
    Tool {
        name: "tensorboard",
        aliases: &[],
        summary: "TensorBoard",
        kind: Kind::Python(python(&["tensorboard"], &["tensorboard"], &["tensorboard"])),
    },
    Tool {
        name: "mlflow",
        aliases: &[],
        summary: "MLflow",
        kind: Kind::Python(python(&["mlflow"], &["mlflow"], &["mlflow"])),
    },
    Tool {
        name: "wandb",
        aliases: &[],
        summary: "Weights and Biases client",
        kind: Kind::Python(python(&["wandb"], &["wandb"], &["wandb"])),
    },
    Tool {
        name: "gradio",
        aliases: &[],
        summary: "Gradio, for a web page in front of a model",
        kind: Kind::Python(python(&["gradio"], &["gradio"], &["gradio"])),
    },
    Tool {
        name: "langchain",
        aliases: &[],
        summary: "LangChain with its community integrations",
        kind: Kind::Python(python(
            &["langchain", "langchain-community"],
            &["langchain", "langchain_community"],
            &["langchain"],
        )),
    },
    Tool {
        name: "chromadb",
        aliases: &[],
        summary: "Chroma vector store",
        kind: Kind::Python(python(&["chromadb"], &["chromadb"], &["chromadb"])),
    },
    Tool {
        name: "faiss",
        aliases: &[],
        summary: "FAISS vector search",
        kind: Kind::Python(PythonTool {
            cpu: &["faiss-cpu"],
            cuda: Some(&["faiss-gpu-cu12"]),
            modules: &["faiss"],
            dists: &["faiss-cpu", "faiss-gpu-cu12"],
            needs: &[],
            gpu_only: false,
        }),
    },
    Tool {
        name: "llamacpp",
        aliases: &["llama-cpp-python"],
        summary: "llama.cpp for Python, with its model server",
        kind: Kind::Python(python(
            &["llama-cpp-python[server]"],
            &["llama_cpp"],
            &["llama-cpp-python"],
        )),
    },
    Tool {
        name: "vllm",
        aliases: &[],
        summary: "vLLM model server",
        kind: Kind::Python(PythonTool {
            cpu: &["vllm"],
            cuda: None,
            modules: &["vllm"],
            dists: &["vllm"],
            needs: &["pytorch"],
            gpu_only: true,
        }),
    },
    Tool {
        name: "ollama",
        aliases: &[],
        summary: "Ollama model server, run for this user",
        kind: Kind::Ollama,
    },
];

fn find(name: &str) -> Option<&'static Tool> {
    let name = name.to_ascii_lowercase();
    TOOLS
        .iter()
        .find(|t| t.name == name || t.aliases.contains(&name.as_str()))
}

// ---------------------------------------------------------------------
// The machine
// ---------------------------------------------------------------------

/// What this machine has by way of NVIDIA GPUs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Gpu {
    /// The driver reports at least one GPU.
    Working,
    /// A GPU is on the bus, but no driver reports it.
    NoDriver,
    /// None.
    None,
}

impl Gpu {
    pub(crate) fn detect() -> Gpu {
        if driver_reports_gpu() {
            Gpu::Working
        } else if nvidia_on_bus(Path::new("/sys/bus/pci/devices")) {
            Gpu::NoDriver
        } else {
            Gpu::None
        }
    }

    fn describe(self) -> &'static str {
        match self {
            Gpu::Working => "found, and its driver reports it",
            Gpu::NoDriver => "found, but no driver reports it",
            Gpu::None => "none found",
        }
    }
}

fn driver_reports_gpu() -> bool {
    Command::new("nvidia-smi")
        .arg("-L")
        .stderr(Stdio::null())
        .output()
        .map(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).contains("GPU "))
        .unwrap_or(false)
}

/// True when a display or 3D controller made by NVIDIA is on the PCI bus.
fn nvidia_on_bus(devices: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(devices) else {
        return false;
    };
    entries.flatten().any(|entry| {
        let read = |name: &str| {
            std::fs::read_to_string(entry.path().join(name))
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
        };
        read("vendor") == "0x10de" && read("class").starts_with("0x03")
    })
}

/// The build to take, and a sentence saying why, for tools that have two.
fn choose_build(asked: Option<Build>, gpu: Gpu, tool: &str) -> (Build, String) {
    match (asked, gpu) {
        (Some(Build::Cpu), _) => (
            Build::Cpu,
            "Taking the build for the processor, as asked.".to_string(),
        ),
        (Some(Build::Cuda), _) => (
            Build::Cuda,
            "Taking the build for NVIDIA GPUs, as asked.".to_string(),
        ),
        (None, Gpu::Working) => (
            Build::Cuda,
            "The driver reports an NVIDIA GPU: taking the build that uses it.".to_string(),
        ),
        (None, Gpu::NoDriver) => (
            Build::Cpu,
            format!(
                "This machine has an NVIDIA GPU, but no driver that reports it, so the build \
                 for the processor is taken.\nWith the driver installed, run: \
                 zernel install {tool} --build cuda"
            ),
        ),
        (None, Gpu::None) => (
            Build::Cpu,
            "No NVIDIA GPU was found: taking the build for the processor.".to_string(),
        ),
    }
}

// ---------------------------------------------------------------------
// The Python environment
// ---------------------------------------------------------------------

/// The interpreter that tools are installed into.
struct Target {
    python: PathBuf,
    /// The environment, in words.
    label: String,
}

/// The environment to install into. A Python the user named or activated
/// is theirs to fill. Otherwise it is the Zernel ML environment, which is
/// created when it is not there yet.
fn target() -> Result<Target> {
    let found = python::interpreter();
    match found.source {
        Source::Named | Source::Activated => Ok(Target {
            python: PathBuf::from(&found.program),
            label: format!(
                "{} ({})",
                found.program.to_string_lossy(),
                found.source.describe()
            ),
        }),
        Source::ZernelEnv | Source::System => {
            let dir = python::env_dir();
            if python::env_python().is_none() {
                create_env(&dir)?;
            }
            let python = python::env_python().ok_or_else(|| {
                anyhow!(
                    "the environment in {} has no interpreter",
                    home_relative(&dir)
                )
            })?;
            Ok(Target {
                python,
                label: format!("the Zernel ML environment, {}", home_relative(&dir)),
            })
        }
    }
}

fn create_env(dir: &Path) -> Result<()> {
    println!(
        "Creating the Zernel ML environment in {}",
        home_relative(dir)
    );
    if let Some(parent) = dir.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("could not create {}", parent.display()))?;
    }
    // With the packages of the system in view: the notebook kernel, NumPy
    // and Matplotlib are already on the image and need not be fetched again.
    let status = Command::new(python::system_python())
        .args(["-m", "venv", "--system-site-packages"])
        .arg(dir)
        .status()
        .context("could not start Python")?;
    if !status.success() {
        let _ = std::fs::remove_dir_all(dir);
        bail!(
            "Python could not create an environment in {}. Its venv module may be missing.",
            home_relative(dir)
        );
    }
    Ok(())
}

#[derive(Serialize)]
struct ProbeAsk<'a> {
    name: &'a str,
    modules: &'a [&'a str],
    dists: &'a [&'a str],
}

#[derive(Deserialize, Default)]
struct ProbeAnswer {
    python: String,
    #[serde(default)]
    prefix: String,
    tools: BTreeMap<String, ProbeTool>,
}

#[derive(Deserialize, Default, Clone)]
struct ProbeTool {
    installed: bool,
    version: Option<String>,
}

/// Asks an interpreter which of the Python tools it holds.
fn probe(python: &Path) -> Result<ProbeAnswer> {
    let ask: Vec<ProbeAsk> = TOOLS
        .iter()
        .filter_map(|t| match &t.kind {
            Kind::Python(p) => Some(ProbeAsk {
                name: t.name,
                modules: p.modules,
                dists: p.dists,
            }),
            Kind::Ollama => None,
        })
        .collect();
    let output = Command::new(python)
        .arg("-c")
        .arg(PROBE)
        .arg(serde_json::to_string(&ask)?)
        .stderr(Stdio::null())
        .output()
        .with_context(|| format!("could not start {}", python.display()))?;
    if !output.status.success() {
        bail!("{} could not be asked what it holds", python.display());
    }
    serde_json::from_slice(&output.stdout)
        .context("the answer of the interpreter was not understood")
}

/// How many times pip may pick a broken download up where it stopped. The
/// CUDA builds of PyTorch are larger than 500 MB, and a slow or busy line
/// used to cost the whole download each time it broke.
const RESUME_RETRIES: &str = "5";

fn pip(python: &Path, args: &[&str]) -> Result<()> {
    let mut args = args.to_vec();
    if args.first() == Some(&"install") && pip_can_resume(python) {
        args.splice(1..1, ["--resume-retries", RESUME_RETRIES]);
    }
    let status = Command::new(python)
        .args(["-m", "pip", "--disable-pip-version-check", "--no-input"])
        .args(&args)
        .status()
        .with_context(|| format!("could not start {}", python.display()))?;
    if !status.success() {
        bail!(
            "pip did not finish ({}). Nothing else was changed.",
            exit_text(&status)
        );
    }
    Ok(())
}

/// True when the pip of `python` resumes broken downloads (pip 25.1 and
/// later); an older pip refuses the option, so it is only given to one
/// that knows it.
fn pip_can_resume(python: &Path) -> bool {
    Command::new(python)
        .args(["-m", "pip", "--version"])
        .stderr(Stdio::null())
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| pip_version(&String::from_utf8_lossy(&o.stdout)))
        .is_some_and(|version| version >= (25, 1))
}

/// The major and minor version in what `pip --version` prints:
/// "pip 25.1.1 from /usr/lib/python3/dist-packages/pip (python 3.13)".
fn pip_version(text: &str) -> Option<(u32, u32)> {
    let mut parts = text
        .strip_prefix("pip ")?
        .split_whitespace()
        .next()?
        .split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next().and_then(|m| m.parse().ok()).unwrap_or(0);
    Some((major, minor))
}

/// The names of the distributions in a list of `pip install` arguments:
/// without options, their values, and extras in square brackets.
/// The options of `pip install` that take a value in the next argument.
/// Every other option stands alone (--no-index, --upgrade, --pre, ...).
const PIP_VALUED: &[&str] = &[
    "-r",
    "--requirement",
    "-c",
    "--constraint",
    "-e",
    "--editable",
    "-i",
    "--index-url",
    "--extra-index-url",
    "-f",
    "--find-links",
    "--trusted-host",
    "-t",
    "--target",
    "--prefix",
    "--root",
    "--platform",
    "--python-version",
    "--implementation",
    "--abi",
    "--src",
    "--upgrade-strategy",
    "--progress-bar",
    "--log",
    "--proxy",
    "--retries",
    "--timeout",
    "--exists-action",
    "--cert",
    "--client-cert",
    "--cache-dir",
    "--global-option",
    "-C",
    "--config-settings",
    "--no-binary",
    "--only-binary",
    "--resume-retries",
    "--report",
    "--root-user-action",
    "--python",
    "--group",
];

fn distributions(args: &[&str]) -> Vec<String> {
    let mut names = Vec::new();
    let mut skip = false;
    for arg in args {
        if skip {
            skip = false;
            continue;
        }
        if arg.starts_with('-') {
            skip = !arg.contains('=') && PIP_VALUED.contains(arg);
            continue;
        }
        let name = arg
            .split(['[', '=', '<', '>', '~', '!'])
            .next()
            .unwrap_or(arg);
        if !name.is_empty() {
            names.push(name.to_string());
        }
    }
    names
}

// ---------------------------------------------------------------------
// Installing and removing
// ---------------------------------------------------------------------

pub fn run(args: InstallArgs) -> Result<()> {
    let wants_list =
        args.list || args.tools.is_empty() || (args.tools.len() == 1 && args.tools[0] == "list");
    if wants_list {
        return list(args.json);
    }
    if args.json {
        bail!("--json goes with --list");
    }

    if args.tools[0] == "pip" {
        if args.remove {
            bail!("--remove takes the names of tools, not of packages");
        }
        return install_packages(&args.tools[1..]);
    }

    // Know every name before anything is changed.
    let mut chosen = Vec::new();
    for name in &args.tools {
        match find(name) {
            Some(tool) => chosen.push(tool),
            None => bail!(
                "`{name}` is not a tool Zernel knows. `zernel install --list` shows them.\n\
                 Any other Python package: zernel install pip {name}"
            ),
        }
    }

    let gpu = Gpu::detect();
    for tool in chosen {
        match (&tool.kind, args.remove) {
            (Kind::Python(spec), false) => install_python(tool, spec, gpu, args.build)?,
            (Kind::Python(spec), true) => remove_python(tool, spec)?,
            (Kind::Ollama, false) => install_ollama(gpu, args.build)?,
            (Kind::Ollama, true) => remove_ollama()?,
        }
    }
    Ok(())
}

fn install_packages(packages: &[String]) -> Result<()> {
    if packages.is_empty() {
        bail!("Name the packages: zernel install pip <package> ...");
    }
    let target = target()?;
    println!("Installing into {}", target.label);
    let mut args = vec!["install"];
    args.extend(packages.iter().map(String::as_str));
    pip(&target.python, &args)?;
    // Only what was installed, without pip's options and their values.
    let names = distributions(&args[1..]);
    println!("Installed: {}", names.join(", "));
    Ok(())
}

fn install_python(tool: &Tool, spec: &PythonTool, gpu: Gpu, asked: Option<Build>) -> Result<()> {
    if spec.gpu_only && gpu != Gpu::Working && asked != Some(Build::Cuda) {
        bail!(
            "{} is of use only with an NVIDIA GPU, and this machine has {}.\n\
             To install it all the same: zernel install {} --build cuda",
            tool.name,
            match gpu {
                Gpu::NoDriver => "one that no driver reports",
                _ => "none",
            },
            tool.name
        );
    }

    let target = target()?;

    // What it builds on comes first, in the same build, so that pip does
    // not fetch a different one as a dependency.
    for need in spec.needs {
        let needed = find(need).expect("a tool names only tools of the list");
        let Kind::Python(needed_spec) = &needed.kind else {
            continue;
        };
        if !probe(&target.python)?
            .tools
            .get(needed.name)
            .is_some_and(|t| t.installed)
        {
            println!(
                "{} builds on {}, which is installed first.",
                tool.name, needed.name
            );
            install_python(needed, needed_spec, gpu, asked)?;
        }
    }

    let packages = match spec.cuda {
        Some(cuda) => {
            let (build, why) = choose_build(asked, gpu, tool.name);
            println!("{why}");
            match build {
                Build::Cuda => cuda,
                Build::Cpu => spec.cpu,
            }
        }
        None => spec.cpu,
    };

    println!("Installing {} into {}", tool.name, target.label);
    let mut args = vec!["install"];
    args.extend_from_slice(packages);
    pip(&target.python, &args)?;

    // Installed is not the same as working: import it once.
    let module = spec.modules[0];
    let check = Command::new(&target.python)
        .args([
            "-c",
            "import importlib, sys; importlib.import_module(sys.argv[1])",
        ])
        .arg(module)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .with_context(|| format!("could not start {}", target.python.display()))?;
    if !check.status.success() {
        let error = String::from_utf8_lossy(&check.stderr);
        bail!(
            "{} was installed but Python cannot import `{}`:\n{}",
            tool.name,
            module,
            error.lines().last().unwrap_or("").trim()
        );
    }

    let version = probe(&target.python)?
        .tools
        .get(tool.name)
        .and_then(|t| t.version.clone())
        .unwrap_or_else(|| "version not known".to_string());
    println!("{} {} is installed.", tool.name, version);

    if tool.name == "pytorch" {
        report_torch_device(&target.python);
    }
    Ok(())
}

/// Says whether the PyTorch that was just installed sees a GPU.
fn report_torch_device(python: &Path) {
    let script = "import torch\n\
                  print('CUDA: available, ' + torch.cuda.get_device_name(0) if torch.cuda.is_available() \
                  else 'CUDA: not available, PyTorch will run on the processor')";
    if let Ok(output) = Command::new(python)
        .args(["-c", script])
        .stderr(Stdio::null())
        .output()
    {
        let text = String::from_utf8_lossy(&output.stdout);
        if let Some(line) = text.lines().next() {
            println!("{line}");
        }
    }
}

fn remove_python(tool: &Tool, spec: &PythonTool) -> Result<()> {
    let found = python::interpreter();
    if found.source == Source::System {
        println!(
            "{} is not installed: there is no Zernel ML environment.",
            tool.name
        );
        return Ok(());
    }
    let python = PathBuf::from(&found.program);
    let mut names = distributions(spec.cpu);
    for name in spec.cuda.map(distributions).unwrap_or_default() {
        if !names.contains(&name) {
            names.push(name);
        }
    }
    // The packages of the system stay: pip is asked only for what the
    // environment itself holds, and refuses the rest.
    println!(
        "Removing {} from {}",
        tool.name,
        found.program.to_string_lossy()
    );
    let mut args = vec!["uninstall", "--yes"];
    args.extend(names.iter().map(String::as_str));
    pip(&python, &args)?;
    println!(
        "{} is removed. Packages it brought along stay in the environment.",
        tool.name
    );
    Ok(())
}

// ---------------------------------------------------------------------
// Ollama
// ---------------------------------------------------------------------

/// Where tools that are not Python are kept. `ZERNEL_TOOLS_DIR` moves it.
fn tools_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("ZERNEL_TOOLS_DIR").filter(|v| !v.is_empty()) {
        return PathBuf::from(dir);
    }
    home().join(".zernel").join("tools")
}

fn home() -> PathBuf {
    dirs::home_dir().unwrap_or_else(|| PathBuf::from("."))
}

fn ollama_dir() -> PathBuf {
    tools_dir().join("ollama")
}

fn ollama_program() -> PathBuf {
    ollama_dir().join("current").join("bin").join("ollama")
}

fn ollama_link() -> PathBuf {
    home().join(".local").join("bin").join("ollama")
}

fn ollama_unit_path() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(|| home().join(".config"))
        .join("systemd")
        .join("user")
        .join(OLLAMA_UNIT)
}

/// The release Zernel installed, read from where `current` points.
fn ollama_installed_version() -> Option<String> {
    if !ollama_program().is_file() {
        return None;
    }
    std::fs::read_link(ollama_dir().join("current"))
        .ok()
        .and_then(|target| target.file_name().map(|n| n.to_string_lossy().into_owned()))
}

/// An `ollama` on the path that Zernel did not install.
fn ollama_from_elsewhere() -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    let ours = ollama_dir();
    std::env::split_paths(&path)
        .map(|dir| dir.join("ollama"))
        .filter(|candidate| candidate.is_file())
        .find(|candidate| {
            std::fs::canonicalize(candidate)
                .map(|real| !real.starts_with(&ours))
                .unwrap_or(true)
        })
}

fn ollama_unit(program: &Path) -> String {
    format!(
        "[Unit]\n\
         Description=Ollama model server for this user (set up by zernel install)\n\
         \n\
         [Service]\n\
         ExecStart={} serve\n\
         Environment=OLLAMA_HOST=127.0.0.1:{OLLAMA_PORT}\n\
         Restart=on-failure\n\
         RestartSec=3\n\
         \n\
         [Install]\n\
         WantedBy=default.target\n",
        program.display()
    )
}

fn install_ollama(gpu: Gpu, asked: Option<Build>) -> Result<()> {
    if std::env::consts::ARCH != "x86_64" || std::env::consts::OS != "linux" {
        bail!("zernel install ollama is for x86-64 Linux");
    }
    if let Some(other) = ollama_from_elsewhere() {
        println!(
            "Ollama is already on this machine at {}, not installed by Zernel. Nothing was changed.",
            other.display()
        );
        return Ok(());
    }

    if ollama_installed_version().as_deref() == Some(OLLAMA_VERSION) {
        println!("Ollama {OLLAMA_VERSION} is already installed.");
    } else {
        for program in ["curl", "tar", "zstd"] {
            if !on_path(program) {
                bail!("`{program}` is needed to fetch Ollama and is not on this machine");
            }
        }
        let (build, why) = choose_build(asked, gpu, "ollama");
        println!("{why}");
        fetch_ollama(build)?;
    }

    start_ollama()
}

/// Downloads the release, checks it and puts it in place. The archive is
/// unpacked as it arrives and never kept, so that it fits where the home
/// folder is small, as in a live session. What was unpacked is thrown
/// away unless the whole download has the checksum named above.
fn fetch_ollama(build: Build) -> Result<()> {
    let url = format!(
        "https://github.com/ollama/ollama/releases/download/v{OLLAMA_VERSION}/ollama-linux-amd64.tar.zst"
    );
    let dir = ollama_dir();
    let incoming = dir.join(format!(".incoming-{OLLAMA_VERSION}"));
    let _ = std::fs::remove_dir_all(&incoming);
    std::fs::create_dir_all(&incoming)
        .with_context(|| format!("could not create {}", incoming.display()))?;

    println!("Fetching Ollama {OLLAMA_VERSION} from its project (about 1.5 GB to download)");
    let outcome = download_and_unpack(&url, &incoming, build);
    let digest = match outcome {
        Ok(digest) => digest,
        Err(error) => {
            let _ = std::fs::remove_dir_all(&incoming);
            return Err(error);
        }
    };
    if digest != OLLAMA_SHA256 {
        let _ = std::fs::remove_dir_all(&incoming);
        bail!(
            "The download does not have the checksum Zernel expects, so it was thrown away.\n\
             expected {OLLAMA_SHA256}\n\
             received {digest}"
        );
    }
    println!("The download matches its checksum.");

    if !incoming.join("bin").join("ollama").is_file() {
        let _ = std::fs::remove_dir_all(&incoming);
        bail!("the archive did not hold bin/ollama");
    }
    let place = dir.join(OLLAMA_VERSION);
    let _ = std::fs::remove_dir_all(&place);
    std::fs::rename(&incoming, &place)
        .with_context(|| format!("could not move the files to {}", place.display()))?;

    let current = dir.join("current");
    let _ = std::fs::remove_file(&current);
    symlink(Path::new(OLLAMA_VERSION), &current)?;

    // Older releases Zernel installed are of no further use.
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            if name != "current" && name.to_string_lossy() != OLLAMA_VERSION {
                let _ = std::fs::remove_dir_all(entry.path());
            }
        }
    }
    Ok(())
}

/// Streams the archive from curl through the checksum into tar. Returns
/// the SHA-256 of everything that was received.
fn download_and_unpack(url: &str, into: &Path, build: Build) -> Result<String> {
    let mut curl = Command::new("curl")
        .args([
            "--fail",
            "--location",
            "--proto",
            "=https",
            "--retry",
            "3",
            "--progress-bar",
            url,
        ])
        .stdout(Stdio::piped())
        .spawn()
        .context("could not start curl")?;

    let mut tar = Command::new("tar");
    tar.args(["--zstd", "--extract", "--file", "-", "--directory"])
        .arg(into);
    if build == Build::Cpu {
        // The parts that only an NVIDIA GPU can use are most of the
        // archive. They are left out where there is no such GPU.
        tar.args(["--wildcards", "--exclude=lib/ollama/cuda_*"]);
    }
    let mut tar = tar
        .stdin(Stdio::piped())
        .spawn()
        .context("could not start tar")?;

    let mut from = curl.stdout.take().expect("curl was given a pipe");
    let mut to = tar.stdin.take().expect("tar was given a pipe");
    let mut hasher = openssl::sha::Sha256::new();
    let mut buffer = vec![0u8; 1 << 16];
    let mut unpacking = true;
    loop {
        let read = from.read(&mut buffer).context("the download broke off")?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
        if unpacking && to.write_all(&buffer[..read]).is_err() {
            // tar gave up: let curl finish being read so both can be reaped.
            unpacking = false;
            let _ = curl.kill();
        }
    }
    drop(to);
    let downloaded = curl.wait().context("curl could not be waited for")?;
    let unpacked = tar.wait().context("tar could not be waited for")?;
    if !unpacked.success() {
        bail!(
            "The archive could not be unpacked into {} ({}). Is there room?",
            into.display(),
            exit_text(&unpacked)
        );
    }
    if !downloaded.success() {
        bail!("The download did not finish ({}).", exit_text(&downloaded));
    }
    Ok(hex(&hasher.finish()))
}

/// Puts `ollama` on the user's path, makes it a service of the user and
/// waits for it to answer.
fn start_ollama() -> Result<()> {
    let program = ollama_program();

    let link = ollama_link();
    if let Some(parent) = link.parent() {
        std::fs::create_dir_all(parent).ok();
    }
    if std::fs::symlink_metadata(&link).is_ok() {
        let _ = std::fs::remove_file(&link);
    }
    symlink(&program, &link)?;

    let unit = ollama_unit_path();
    if let Some(parent) = unit.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("could not create {}", parent.display()))?;
    }
    std::fs::write(&unit, ollama_unit(&program))
        .with_context(|| format!("could not write {}", unit.display()))?;

    let started = systemctl(&["daemon-reload"]) && systemctl(&["enable", "--now", OLLAMA_UNIT]);
    let command = if on_path_dir(link.parent().unwrap_or(Path::new("."))) {
        "ollama".to_string()
    } else {
        home_relative(&link)
    };

    if started {
        let mut version = None;
        for _ in 0..40 {
            version = server_version(OLLAMA_PORT);
            if version.is_some() {
                break;
            }
            std::thread::sleep(Duration::from_millis(500));
        }
        match version {
            Some(version) => println!(
                "Ollama {version} is running for you on 127.0.0.1:{OLLAMA_PORT}, and starts when you sign in."
            ),
            None => bail!(
                "Ollama was installed and its service started, but it does not answer on \
                 127.0.0.1:{OLLAMA_PORT}.\nSee: systemctl --user status {OLLAMA_UNIT}"
            ),
        }
    } else {
        println!(
            "Ollama is installed, but it could not be made a service of your session here.\n\
             Start it by hand: {command} serve"
        );
    }

    match server_models(OLLAMA_PORT) {
        Some(models) if !models.is_empty() => println!("Its models: {}", models.join(", ")),
        _ => println!("It has no models yet. Fetch one with: {command} pull <model>"),
    }
    if command != "ollama" {
        println!("After the next sign-in, the command is on your path as `ollama`.");
    }
    println!("Zernel ML Studio lists the server and its models under Model servers.");
    Ok(())
}

fn remove_ollama() -> Result<()> {
    if ollama_installed_version().is_none() && !ollama_unit_path().exists() {
        match ollama_from_elsewhere() {
            Some(other) => println!(
                "The Ollama at {} was not installed by Zernel and is left alone.",
                other.display()
            ),
            None => println!("Ollama is not installed."),
        }
        return Ok(());
    }
    systemctl(&["disable", "--now", OLLAMA_UNIT]);
    let _ = std::fs::remove_file(ollama_unit_path());
    systemctl(&["daemon-reload"]);

    let link = ollama_link();
    if std::fs::read_link(&link).is_ok_and(|target| target.starts_with(ollama_dir())) {
        let _ = std::fs::remove_file(&link);
    }
    let dir = ollama_dir();
    if dir.exists() {
        std::fs::remove_dir_all(&dir)
            .with_context(|| format!("could not remove {}", dir.display()))?;
    }
    println!("Ollama is removed and its service is gone.");
    let models = home().join(".ollama");
    if models.exists() {
        println!(
            "The models it fetched are still in {}. Delete that folder to free the space.",
            home_relative(&models)
        );
    }
    Ok(())
}

fn systemctl(args: &[&str]) -> bool {
    Command::new("systemctl")
        .arg("--user")
        .args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

/// The version of the Ollama that answers on this machine, if one does.
pub(crate) fn ollama_answering() -> Option<String> {
    server_version(OLLAMA_PORT)
}

/// The version a server on this machine states at `/api/version`, as
/// Ollama does. `None` when nothing answers there.
fn server_version(port: u16) -> Option<String> {
    server_get(port, "/api/version")?
        .get("version")?
        .as_str()
        .map(str::to_string)
}

/// The names of the models an Ollama on this machine holds (`/api/tags`).
fn server_models(port: u16) -> Option<Vec<String>> {
    let answer = server_get(port, "/api/tags")?;
    Some(
        answer
            .get("models")?
            .as_array()?
            .iter()
            .filter_map(|model| model.get("name")?.as_str().map(str::to_string))
            .collect(),
    )
}

/// The JSON a server on this machine answers a GET with. `None` when
/// nothing answers, or not with 200 and JSON.
fn server_get(port: u16, path: &str) -> Option<serde_json::Value> {
    let address = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    let mut stream =
        std::net::TcpStream::connect_timeout(&address, Duration::from_millis(400)).ok()?;
    stream.set_read_timeout(Some(Duration::from_secs(2))).ok()?;
    stream
        .set_write_timeout(Some(Duration::from_secs(2)))
        .ok()?;
    stream
        .write_all(format!("GET {path} HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\n\r\n").as_bytes())
        .ok()?;
    let mut answer = String::new();
    stream.read_to_string(&mut answer).ok()?;
    let (head, body) = answer.split_once("\r\n\r\n")?;
    if !head.starts_with("HTTP/1.") || !head.contains(" 200") {
        return None;
    }
    serde_json::from_str(body.trim()).ok()
}

// ---------------------------------------------------------------------
// The list
// ---------------------------------------------------------------------

#[derive(Serialize)]
struct ListJson {
    schema: u32,
    environment: EnvironmentJson,
    nvidia_gpu: &'static str,
    tools: Vec<ToolJson>,
}

#[derive(Serialize)]
struct EnvironmentJson {
    /// The folder of the Zernel ML environment.
    path: String,
    /// Whether it has been created.
    exists: bool,
    /// The interpreter the answers come from.
    python: String,
    /// Its version.
    python_version: Option<String>,
    /// Where that interpreter was found: named, activated, zernel or system.
    source: &'static str,
}

#[derive(Serialize)]
struct ToolJson {
    name: &'static str,
    summary: &'static str,
    /// python or server.
    kind: &'static str,
    installed: bool,
    version: Option<String>,
    /// Only for servers: whether it answers now.
    #[serde(skip_serializing_if = "Option::is_none")]
    running: Option<bool>,
    /// Of use only with an NVIDIA GPU.
    needs_nvidia_gpu: bool,
}

fn list(json: bool) -> Result<()> {
    let found = python::interpreter();
    let python = PathBuf::from(&found.program);
    let answer = probe(&python).unwrap_or_default();
    let gpu = Gpu::detect();

    let tools: Vec<ToolJson> = TOOLS
        .iter()
        .map(|tool| match &tool.kind {
            Kind::Python(spec) => {
                let state = answer.tools.get(tool.name).cloned().unwrap_or_default();
                ToolJson {
                    name: tool.name,
                    summary: tool.summary,
                    kind: "python",
                    installed: state.installed,
                    version: state.version,
                    running: None,
                    needs_nvidia_gpu: spec.gpu_only,
                }
            }
            Kind::Ollama => {
                let ours = ollama_installed_version();
                let elsewhere = ollama_from_elsewhere().is_some();
                let running = server_version(OLLAMA_PORT);
                ToolJson {
                    name: tool.name,
                    summary: tool.summary,
                    kind: "server",
                    installed: ours.is_some() || elsewhere,
                    version: ours.or_else(|| running.clone()),
                    running: Some(running.is_some()),
                    needs_nvidia_gpu: false,
                }
            }
        })
        .collect();

    let environment = EnvironmentJson {
        path: python::env_dir().to_string_lossy().into_owned(),
        exists: python::env_python().is_some(),
        python: found.program.to_string_lossy().into_owned(),
        python_version: (!answer.python.is_empty()).then(|| answer.python.clone()),
        source: match found.source {
            Source::Named => "named",
            Source::Activated => "activated",
            Source::ZernelEnv => "zernel",
            Source::System => "system",
        },
    };

    if json {
        let out = ListJson {
            schema: 1,
            environment,
            nvidia_gpu: match gpu {
                Gpu::Working => "working",
                Gpu::NoDriver => "no_driver",
                Gpu::None => "none",
            },
            tools,
        };
        println!("{}", serde_json::to_string(&out)?);
        return Ok(());
    }

    match found.source {
        Source::ZernelEnv => println!(
            "Zernel ML environment: {}",
            home_relative(&python::env_dir())
        ),
        Source::System => println!(
            "Zernel ML environment: not created yet. The first install creates it in {}",
            home_relative(&python::env_dir())
        ),
        Source::Named | Source::Activated => println!(
            "Python: {} ({}). Tools are installed there.",
            found.program.to_string_lossy(),
            found.source.describe()
        ),
    }
    if let Some(version) = &environment.python_version {
        println!("Python {version}");
    }
    println!("NVIDIA GPU: {}", gpu.describe());
    println!();
    println!("{:<14}{:<24}What it is", "Tool", "State");
    for tool in &tools {
        let state = match (tool.installed, &tool.version, tool.running) {
            (true, Some(version), Some(true)) => format!("{version}, running"),
            (true, Some(version), Some(false)) => format!("{version}, not running"),
            (true, None, Some(true)) => "installed, running".to_string(),
            (true, None, Some(false)) => "installed, not running".to_string(),
            (true, Some(version), None) => version.clone(),
            (true, None, None) => "installed".to_string(),
            (false, _, _) if tool.needs_nvidia_gpu && gpu != Gpu::Working => {
                "needs an NVIDIA GPU".to_string()
            }
            (false, _, _) => "not installed".to_string(),
        };
        println!("{:<14}{:<24}{}", tool.name, state, tool.summary);
    }
    println!();
    println!("Install with: zernel install <tool>");
    println!("Any other Python package: zernel install pip <package>");
    Ok(())
}

// ---------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------

/// A path with the home folder written as `~`.
fn home_relative(path: &Path) -> String {
    match dirs::home_dir() {
        Some(home) => shorten(path, &home),
        None => path.display().to_string(),
    }
}

fn shorten(path: &Path, home: &Path) -> String {
    match path.strip_prefix(home) {
        Ok(rest) if rest.as_os_str().is_empty() => "~".to_string(),
        Ok(rest) => format!("~/{}", rest.display()),
        Err(_) => path.display().to_string(),
    }
}

fn exit_text(status: &std::process::ExitStatus) -> String {
    match status.code() {
        Some(code) => format!("exit code {code}"),
        None => "stopped by a signal".to_string(),
    }
}

fn on_path(program: &str) -> bool {
    std::env::var_os("PATH")
        .is_some_and(|path| std::env::split_paths(&path).any(|dir| dir.join(program).is_file()))
}

fn on_path_dir(dir: &Path) -> bool {
    std::env::var_os("PATH")
        .is_some_and(|path| std::env::split_paths(&path).any(|entry| entry == dir))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(unix)]
fn symlink(target: &Path, link: &Path) -> Result<()> {
    std::os::unix::fs::symlink(target, link)
        .with_context(|| format!("could not create the link {}", link.display()))
}

#[cfg(not(unix))]
fn symlink(_target: &Path, link: &Path) -> Result<()> {
    bail!(
        "links such as {} are not made on this system",
        link.display()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_tool_has_one_name_and_names_only_tools_it_builds_on() {
        let mut names: Vec<&str> = TOOLS
            .iter()
            .flat_map(|t| std::iter::once(t.name).chain(t.aliases.iter().copied()))
            .collect();
        let count = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), count, "a name or alias is used twice");

        for tool in TOOLS {
            assert!(!tool.summary.is_empty());
            assert!(tool.name.len() < 14, "{} does not fit the list", tool.name);
            if let Kind::Python(spec) = &tool.kind {
                assert!(!spec.modules.is_empty(), "{}", tool.name);
                assert!(!spec.dists.is_empty(), "{}", tool.name);
                assert!(!distributions(spec.cpu).is_empty(), "{}", tool.name);
                for need in spec.needs {
                    let needed = find(need).unwrap_or_else(|| panic!("{need} is not a tool"));
                    assert!(matches!(needed.kind, Kind::Python(_)));
                    assert_ne!(needed.name, tool.name);
                }
            }
        }
    }

    #[test]
    fn tools_are_found_by_name_alias_and_any_case() {
        assert_eq!(find("pytorch").unwrap().name, "pytorch");
        assert_eq!(find("torch").unwrap().name, "pytorch");
        assert_eq!(find("Scikit-Learn").unwrap().name, "sklearn");
        assert!(find("nosuchtool").is_none());
        assert!(find("pip").is_none(), "pip is a way in, not a tool");
    }

    #[test]
    fn distributions_are_the_package_names_without_options_and_extras() {
        assert_eq!(
            distributions(&["torch", "torchvision", "--index-url", "https://x/whl/cpu"]),
            ["torch", "torchvision"]
        );
        assert_eq!(distributions(&["jax[cuda12]"]), ["jax"]);
        assert_eq!(
            distributions(&["--extra-index-url=https://x", "cudf-cu12>=1"]),
            ["cudf-cu12"]
        );
        assert_eq!(
            distributions(&[
                "--no-index",
                "--find-links",
                "/home/u/wheels",
                "torch",
                "-U",
                "numpy"
            ]),
            ["torch", "numpy"]
        );
    }

    #[test]
    fn the_build_follows_what_was_asked_and_then_the_machine() {
        assert_eq!(choose_build(None, Gpu::Working, "pytorch").0, Build::Cuda);
        assert_eq!(choose_build(None, Gpu::None, "pytorch").0, Build::Cpu);
        let (build, why) = choose_build(None, Gpu::NoDriver, "pytorch");
        assert_eq!(build, Build::Cpu);
        assert!(why.contains("zernel install pytorch --build cuda"));
        assert_eq!(
            choose_build(Some(Build::Cpu), Gpu::Working, "pytorch").0,
            Build::Cpu
        );
        assert_eq!(
            choose_build(Some(Build::Cuda), Gpu::None, "pytorch").0,
            Build::Cuda
        );
    }

    #[test]
    fn an_nvidia_display_controller_on_the_bus_is_seen() {
        let dir = tempfile::tempdir().unwrap();
        let device = |name: &str, vendor: &str, class: &str| {
            let path = dir.path().join(name);
            std::fs::create_dir_all(&path).unwrap();
            std::fs::write(path.join("vendor"), format!("{vendor}\n")).unwrap();
            std::fs::write(path.join("class"), format!("{class}\n")).unwrap();
        };
        device("0000:00:02.0", "0x8086", "0x030000");
        device("0000:00:1f.3", "0x10de", "0x040300"); // NVIDIA audio is not a GPU
        assert!(!nvidia_on_bus(dir.path()));
        device("0000:01:00.0", "0x10de", "0x030200");
        assert!(nvidia_on_bus(dir.path()));
        assert!(!nvidia_on_bus(&dir.path().join("missing")));
    }

    #[test]
    fn the_unit_runs_the_program_it_is_given_on_localhost() {
        let unit = ollama_unit(Path::new("/home/u/.zernel/tools/ollama/current/bin/ollama"));
        assert!(unit.contains("ExecStart=/home/u/.zernel/tools/ollama/current/bin/ollama serve\n"));
        assert!(unit.contains("Environment=OLLAMA_HOST=127.0.0.1:11434\n"));
        assert!(unit.contains("WantedBy=default.target"));
    }

    #[test]
    fn paths_under_home_are_written_with_a_tilde() {
        let home = Path::new("/home/u");
        assert_eq!(
            shorten(Path::new("/home/u/.zernel/ml-env"), home),
            "~/.zernel/ml-env"
        );
        assert_eq!(shorten(Path::new("/home/u"), home), "~");
        assert_eq!(shorten(Path::new("/opt/x"), home), "/opt/x");
    }

    #[test]
    fn a_checksum_is_written_in_lowercase_hex() {
        assert_eq!(hex(&[0x00, 0x0f, 0xa0, 0xff]), "000fa0ff");
        assert_eq!(OLLAMA_SHA256.len(), 64);
        assert!(OLLAMA_SHA256
            .chars()
            .all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c)));
    }

    #[test]
    fn the_probe_program_is_python_that_compiles() {
        let python = python::system_python();
        let Ok(output) = Command::new(&python)
            .args([
                "-c",
                "import sys; compile(sys.stdin.read(), 'install_probe.py', 'exec')",
            ])
            .stdin(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .and_then(|mut child| {
                child.stdin.take().unwrap().write_all(PROBE.as_bytes())?;
                child.wait_with_output()
            })
        else {
            eprintln!("no Python on this machine: the probe program was not compiled");
            return;
        };
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    fn nothing_answering_is_no_version() {
        // Port 9 (discard) is closed on a test machine.
        assert_eq!(server_version(9), None);
    }

    #[test]
    fn the_pip_version_is_read_from_what_pip_prints() {
        assert_eq!(
            pip_version("pip 25.1.1 from /usr/lib/python3/dist-packages/pip (python 3.13)\n"),
            Some((25, 1))
        );
        assert_eq!(pip_version("pip 24.0 from /x (python 3.12)"), Some((24, 0)));
        assert_eq!(pip_version("pip 26 from /x"), Some((26, 0)));
        assert_eq!(pip_version("something else"), None);
        assert!(pip_version("pip 25.1.1 from /x").unwrap() >= (25, 1));
        assert!(pip_version("pip 24.3.1 from /x").unwrap() < (25, 1));
    }
}
