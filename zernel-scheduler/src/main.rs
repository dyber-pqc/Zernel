// Copyright (C) 2026 Dyber, Inc. GPL-2.0
//
// zernel-scheduler: starts Zernel's CPU scheduling policy.
//
// The policy is a set of layers for scx_layered, the sched_ext scheduler of
// the sched-ext project (packaged as zernel-scx-layered): training runs
// started with `zernel run` first, the desktop next, everything else with a
// share kept for it (layers.json beside this crate). This program checks
// that the kernel can take a sched_ext scheduler and that the layers are
// well formed, and then becomes scx_layered, so that systemd watches the
// scheduler itself. If scx_layered stops, or the kernel's watchdog throws it
// out, the kernel's own scheduler takes over again on its own.

use anyhow::{bail, Context, Result};
use clap::Parser;
use serde_json::Value;
use std::path::{Path, PathBuf};

/// Where zernel-scx-layered installs scx_layered.
const SCX_LAYERED: &str = "/usr/libexec/zernel/scx_layered";
/// The layers zernel-scheduler ships.
const SHIPPED_LAYERS: &str = "/usr/share/zernel/scheduler/layers.json";
/// Layers of this machine's own, used instead of the shipped ones if present.
const LOCAL_LAYERS: &str = "/etc/zernel/scheduler/layers.json";
/// Present only on a kernel with sched_ext.
const SCHED_EXT: &str = "/sys/kernel/sched_ext";

#[derive(Parser)]
#[command(name = "zernel-scheduler")]
#[command(about = "Start Zernel's CPU scheduling policy (scx_layered on sched_ext)")]
#[command(version)]
struct Args {
    /// Layers to use. Default: /etc/zernel/scheduler/layers.json if it
    /// exists, else /usr/share/zernel/scheduler/layers.json.
    #[arg(long, env = "ZERNEL_SCHEDULER_LAYERS")]
    layers: Option<PathBuf>,

    /// Check the layers, print them and exit, without starting anything.
    #[arg(long)]
    check_config: bool,

    /// The scx_layered to start.
    #[arg(long, default_value = SCX_LAYERED, hide = true)]
    scx_layered: PathBuf,
}

fn main() {
    if let Err(e) = run(Args::parse()) {
        eprintln!("zernel-scheduler: {e:#}");
        std::process::exit(1);
    }
}

fn run(args: Args) -> Result<()> {
    let layers = args.layers.unwrap_or_else(default_layers);
    let text = std::fs::read_to_string(&layers)
        .with_context(|| format!("cannot read the layers in {}", layers.display()))?;
    let names =
        check_layers(&text).with_context(|| format!("the layers in {}", layers.display()))?;

    if args.check_config {
        println!("Layers in {}:", layers.display());
        for name in names {
            println!("  {name}");
        }
        return Ok(());
    }

    match KernelState::read(Path::new(SCHED_EXT)) {
        KernelState::Unsupported => bail!(
            "this kernel has no sched_ext (CONFIG_SCHED_CLASS_EXT), so Zernel's \
             scheduling policy cannot run. The kernel's own scheduler stays in charge."
        ),
        KernelState::Running(ops) if !ops.starts_with("layered") => {
            bail!("another sched_ext scheduler ({ops}) is running. Stop it first.")
        }
        _ => {}
    }

    if !args.scx_layered.is_file() {
        bail!(
            "{} is not there. Install it with: sudo apt install zernel-scx-layered",
            args.scx_layered.display()
        );
    }

    start(&args.scx_layered, &layers)
}

fn default_layers() -> PathBuf {
    if Path::new(LOCAL_LAYERS).exists() {
        PathBuf::from(LOCAL_LAYERS)
    } else {
        PathBuf::from(SHIPPED_LAYERS)
    }
}

/// Becomes scx_layered with the layers: the process systemd started is then
/// the scheduler itself.
#[cfg(unix)]
fn start(scx_layered: &Path, layers: &Path) -> Result<()> {
    use std::os::unix::process::CommandExt;
    let error = std::process::Command::new(scx_layered)
        .arg(format!("f:{}", layers.display()))
        .exec();
    Err(error).with_context(|| format!("cannot start {}", scx_layered.display()))
}

#[cfg(not(unix))]
fn start(_scx_layered: &Path, _layers: &Path) -> Result<()> {
    bail!("sched_ext schedulers run on Linux only")
}

/// What the kernel says about sched_ext.
#[derive(Debug, PartialEq)]
enum KernelState {
    /// No sched_ext in this kernel.
    Unsupported,
    /// sched_ext is there and no scheduler of it is running.
    Idle,
    /// A sched_ext scheduler is running, by the name it gave the kernel.
    Running(String),
}

impl KernelState {
    fn read(sched_ext: &Path) -> Self {
        let Ok(state) = std::fs::read_to_string(sched_ext.join("state")) else {
            return Self::Unsupported;
        };
        if state.trim() == "disabled" {
            return Self::Idle;
        }
        let ops = std::fs::read_to_string(sched_ext.join("root/ops")).unwrap_or_default();
        Self::Running(ops.trim().to_string())
    }
}

/// Checks the layers the way scx_layered reads them, so that a mistake is
/// found before the scheduler is started, and returns their names.
fn check_layers(text: &str) -> Result<Vec<String>> {
    let value: Value = serde_json::from_str(text).context("not JSON")?;
    let Some(layers) = value.as_array() else {
        bail!("not a list of layers");
    };
    if layers.is_empty() {
        bail!("no layers");
    }
    let mut names = Vec::new();
    for (i, layer) in layers.iter().enumerate() {
        let n = i + 1;
        let name = layer
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .with_context(|| format!("layer {n} has no name"))?;
        let matches = layer
            .get("matches")
            .and_then(Value::as_array)
            .with_context(|| format!("layer '{name}' has no list of matches"))?;
        if matches.iter().any(|group| !group.is_array()) {
            bail!("layer '{name}': each match group must be a list");
        }
        // scx_layered 1.1.5 takes CgroupContains but never matches it: its
        // substring search reads a counter before setting it. A layer
        // written with it would quietly hold no process.
        let contains = matches
            .iter()
            .filter_map(Value::as_array)
            .flatten()
            .any(|m| m.get("CgroupContains").is_some());
        if contains {
            bail!(
                "layer '{name}': CgroupContains does not match in scx_layered 1.1.5; \
                 use CgroupRegex (for example \"zernel-run-\") or CgroupPrefix"
            );
        }
        let kind = layer
            .get("kind")
            .and_then(Value::as_object)
            .with_context(|| format!("layer '{name}' has no kind"))?;
        let kinds: Vec<&String> = kind.keys().collect();
        match kinds.as_slice() {
            [k] if ["Confined", "Grouped", "Open"].contains(&k.as_str()) => {}
            _ => bail!("layer '{name}': the kind must be one of Confined, Grouped, Open"),
        }
        let settings = kind.values().next().and_then(Value::as_object);
        if kinds[0] != "Open" && settings.and_then(|s| s.get("util_range")).is_none() {
            bail!("layer '{name}': a {} layer needs a util_range", kinds[0]);
        }
        names.push(name.to_string());
    }
    // scx_layered puts a process that no layer matches nowhere: the last
    // layer must take every process.
    let last = &layers[layers.len() - 1];
    let catch_all = last["matches"].as_array().is_some_and(|groups| {
        groups.len() == 1 && groups[0].as_array().is_some_and(|g| g.is_empty())
    });
    if !catch_all {
        bail!("the last layer must match every process: \"matches\": [[]]");
    }
    Ok(names)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shipped_layers_are_well_formed() {
        let names = check_layers(include_str!("../layers.json")).unwrap();
        assert_eq!(names, ["training", "desktop", "everything else"]);
    }

    #[test]
    fn the_training_layer_matches_the_scopes_of_zernel_run() {
        let value: Value = serde_json::from_str(include_str!("../layers.json")).unwrap();
        // zernel-cli names the scope of a run zernel-run-<experiment>.scope.
        assert_eq!(
            value[0]["matches"][0][0]["CgroupRegex"],
            "/zernel-run-[^/]*\\.scope$"
        );
    }

    #[test]
    fn cgroup_contains_is_refused() {
        let text = r#"[
            {"name": "a", "matches": [[{"CgroupContains": "x"}]], "kind": {"Open": {}}},
            {"name": "b", "matches": [[]], "kind": {"Open": {}}}
        ]"#;
        let error = check_layers(text).unwrap_err().to_string();
        assert!(error.contains("CgroupRegex"), "{error}");
    }

    #[test]
    fn layers_without_a_catch_all_are_refused() {
        let text = r#"[{"name": "a", "matches": [[{"CommPrefix": "x"}]], "kind": {"Open": {}}}]"#;
        let error = check_layers(text).unwrap_err().to_string();
        assert!(error.contains("last layer"), "{error}");
    }

    #[test]
    fn a_grouped_layer_needs_a_util_range() {
        let text = r#"[
            {"name": "a", "matches": [[{"CommPrefix": "x"}]], "kind": {"Grouped": {}}},
            {"name": "b", "matches": [[]], "kind": {"Open": {}}}
        ]"#;
        assert!(check_layers(text)
            .unwrap_err()
            .to_string()
            .contains("util_range"));
    }

    #[test]
    fn an_unknown_kind_is_refused() {
        let text = r#"[{"name": "a", "matches": [[]], "kind": {"Fast": {}}}]"#;
        assert!(check_layers(text).unwrap_err().to_string().contains("kind"));
    }

    #[test]
    fn the_kernel_state_is_read_from_sysfs() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(
            KernelState::read(&dir.path().join("none")),
            KernelState::Unsupported
        );
        std::fs::write(dir.path().join("state"), "disabled\n").unwrap();
        assert_eq!(KernelState::read(dir.path()), KernelState::Idle);
        std::fs::write(dir.path().join("state"), "enabled\n").unwrap();
        std::fs::create_dir(dir.path().join("root")).unwrap();
        std::fs::write(dir.path().join("root/ops"), "layered_1.1.5\n").unwrap();
        assert_eq!(
            KernelState::read(dir.path()),
            KernelState::Running("layered_1.1.5".into())
        );
    }
}
