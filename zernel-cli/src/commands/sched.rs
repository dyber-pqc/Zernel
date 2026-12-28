// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! `zernel sched`: Zernel's CPU scheduling policy, and the scope `zernel
//! run` puts each run in so that the policy can tell its processes apart.
//!
//! The policy is zernel-scheduler.service, which runs scx_layered with
//! Zernel's layers (zernel-scheduler/layers.json). Its first layer takes
//! every process in a cgroup whose path contains `zernel-run-`: the
//! systemd scope a run is started in. Without the service, or on a kernel
//! without sched_ext, a scope changes nothing about how a run is scheduled.

use anyhow::{bail, Context, Result};
use clap::Subcommand;
use serde_json::json;
use std::path::Path;
use std::time::Duration;

const SCHED_EXT: &str = "/sys/kernel/sched_ext";
const SERVICE: &str = "zernel-scheduler.service";
const SHIPPED_LAYERS: &str = "/usr/share/zernel/scheduler/layers.json";
const LOCAL_LAYERS: &str = "/etc/zernel/scheduler/layers.json";
/// The beginning of the name of a run's scope, which the layers match.
pub const SCOPE_PREFIX: &str = "zernel-run-";

#[derive(Subcommand)]
pub enum SchedCommands {
    /// Whether the policy is on, and whether this kernel can run it
    Status {
        /// Print JSON for other programs to read
        #[arg(long)]
        json: bool,
    },
    /// Switch the policy on, now and at every start (asks for an administrator)
    On,
    /// Switch the policy off, now and at every start (asks for an administrator)
    Off,
}

/// What the kernel says about sched_ext.
#[derive(Debug, Clone, PartialEq)]
pub enum Kernel {
    /// This kernel has no sched_ext.
    Unsupported,
    /// sched_ext is there and none of its schedulers runs.
    Idle,
    /// A sched_ext scheduler runs, by the name it gave the kernel.
    Running(String),
}

impl Kernel {
    pub fn read() -> Self {
        Self::read_from(Path::new(SCHED_EXT))
    }

    fn read_from(sched_ext: &Path) -> Self {
        let Ok(state) = std::fs::read_to_string(sched_ext.join("state")) else {
            return Self::Unsupported;
        };
        if state.trim() == "disabled" {
            return Self::Idle;
        }
        let ops = std::fs::read_to_string(sched_ext.join("root/ops")).unwrap_or_default();
        Self::Running(ops.trim().to_string())
    }

    /// True when the scheduler that runs is scx_layered, which is what
    /// zernel-scheduler starts. Its name in the kernel is layered_<version>.
    pub fn is_zernel_policy(&self) -> bool {
        matches!(self, Self::Running(ops) if ops.starts_with("layered"))
    }
}

/// The name of the scope of a run.
pub fn scope_unit(experiment: &str) -> String {
    format!("{SCOPE_PREFIX}{experiment}")
}

/// Whether a run started now can have a scope of its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    /// It can: `systemd-run --user --scope` puts it in one.
    Possible,
    /// This user has no systemd service manager here: most containers,
    /// `sudo`, systems without systemd.
    NoManager,
    /// The manager is there, but stops shortly after this user's last
    /// login ends, and takes its scopes with it. A run left going in tmux
    /// or under nohup over SSH would end at logout, where without a scope
    /// it goes on. Lingering (`loginctl enable-linger`) keeps the manager.
    WouldEndAtLogout,
}

/// Whether a run started now can have a scope of its own. In a desktop
/// session the scope ends with the session, as the terminal the run was
/// started from does; elsewhere only a user with lingering on gets one.
pub async fn run_scope() -> Scope {
    if !manager_answers().await {
        return Scope::NoManager;
    }
    let desktop = matches!(
        std::env::var("XDG_SESSION_TYPE").as_deref(),
        Ok("wayland") | Ok("x11")
    );
    if desktop || lingering() {
        Scope::Possible
    } else {
        Scope::WouldEndAtLogout
    }
}

/// True when systemd keeps this user's service manager without a login.
fn lingering() -> bool {
    let user = std::env::var("USER").or_else(|_| std::env::var("LOGNAME"));
    user.is_ok_and(|name| {
        !name.is_empty()
            && !name.contains('/')
            && Path::new("/var/lib/systemd/linger").join(name).exists()
    })
}

/// True when this user's systemd service manager answers, so that
/// `systemd-run --user --scope` can make a scope.
async fn manager_answers() -> bool {
    if !cfg!(target_os = "linux") || which("systemd-run").is_none() {
        return false;
    }
    let asked = tokio::process::Command::new("systemctl")
        .args(["--user", "is-system-running"])
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true)
        .output();
    match tokio::time::timeout(Duration::from_secs(3), asked).await {
        // A state, whatever the exit code: degraded means a unit failed,
        // and the manager still answers.
        Ok(Ok(output)) => matches!(
            String::from_utf8_lossy(&output.stdout).trim(),
            "running" | "degraded" | "starting" | "initializing"
        ),
        _ => false,
    }
}

fn which(program: &str) -> Option<std::path::PathBuf> {
    std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|dir| dir.join(program))
            .find(|path| path.is_file())
    })
}

pub async fn run(cmd: SchedCommands) -> Result<()> {
    match cmd {
        SchedCommands::Status { json } => status(json).await,
        SchedCommands::On => switch(true).await,
        SchedCommands::Off => switch(false).await,
    }
}

fn kernel_release() -> String {
    std::fs::read_to_string("/proc/sys/kernel/osrelease")
        .map(|s| s.trim().to_string())
        .unwrap_or_default()
}

fn layers_in_use() -> &'static str {
    if Path::new(LOCAL_LAYERS).exists() {
        LOCAL_LAYERS
    } else {
        SHIPPED_LAYERS
    }
}

/// `systemctl <verb> zernel-scheduler.service`, its answer as one word.
fn service_state(verb: &str) -> String {
    std::process::Command::new("systemctl")
        .args([verb, SERVICE])
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "not installed".into())
}

/// The scopes of this user's runs that are going now.
fn runs_in_scopes() -> Vec<String> {
    let Ok(output) = std::process::Command::new("systemctl")
        .args([
            "--user",
            "list-units",
            "--type=scope",
            "--state=running",
            "--plain",
            "--no-legend",
        ])
        .arg(format!("{SCOPE_PREFIX}*"))
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
    else {
        return Vec::new();
    };
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter_map(|line| line.split_whitespace().next())
        .filter_map(|unit| unit.strip_prefix(SCOPE_PREFIX))
        .filter_map(|rest| rest.strip_suffix(".scope"))
        .map(str::to_string)
        .collect()
}

async fn status(as_json: bool) -> Result<()> {
    let kernel = Kernel::read();
    let release = kernel_release();
    let enabled = service_state("is-enabled");
    let active = service_state("is-active");
    let runs = runs_in_scopes();
    let scope = run_scope().await;

    if as_json {
        let (sched_ext, running) = match &kernel {
            Kernel::Unsupported => (false, None),
            Kernel::Idle => (true, None),
            Kernel::Running(ops) => (true, Some(ops.clone())),
        };
        let out = json!({
            "schema": 1,
            "kernel": release,
            "sched_ext": sched_ext,
            "running_scheduler": running,
            "policy_on": kernel.is_zernel_policy(),
            "service_enabled": enabled,
            "service_active": active,
            "layers": layers_in_use(),
            "run_scope": match scope {
                Scope::Possible => "possible",
                Scope::NoManager => "no service manager",
                Scope::WouldEndAtLogout => "would end at logout",
            },
            "runs_in_scopes": runs,
        });
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    println!("Zernel CPU scheduling policy");
    println!();
    match &kernel {
        Kernel::Unsupported => {
            println!("  Kernel:   {release}, without sched_ext");
            println!(
                "  Policy:   cannot run on this kernel; the kernel's own scheduler is in charge"
            );
        }
        Kernel::Idle => {
            println!("  Kernel:   {release}, with sched_ext");
            println!("  Policy:   off; the kernel's own scheduler is in charge");
        }
        Kernel::Running(ops) if kernel.is_zernel_policy() => {
            println!("  Kernel:   {release}, with sched_ext");
            println!(
                "  Policy:   on ({ops}, with the layers in {})",
                layers_in_use()
            );
        }
        Kernel::Running(ops) => {
            println!("  Kernel:   {release}, with sched_ext");
            println!("  Policy:   off; another sched_ext scheduler runs: {ops}");
        }
    }
    println!("  Service:  {SERVICE} {enabled}, {active}");
    match scope {
        Scope::Possible => match runs.len() {
            0 => println!("  Runs:     each in a scope of its own; none going now"),
            1 => println!(
                "  Runs:     each in a scope of its own; 1 going now: {}",
                runs[0]
            ),
            n => println!("  Runs:     each in a scope of its own; {n} going now"),
        },
        Scope::NoManager => {
            println!("  Runs:     not in a scope of their own here (no systemd service manager");
            println!(
                "            for this user), so the policy cannot tell them from other processes"
            );
        }
        Scope::WouldEndAtLogout => {
            println!("  Runs:     not in a scope of their own from this login: without lingering,");
            println!("            the scope would end when you log out, and the run with it.");
            // On a kernel without sched_ext, lingering would change nothing.
            if !matches!(kernel, Kernel::Unsupported) {
                println!(
                    "            To give runs started over SSH the CPU first: loginctl enable-linger"
                );
            }
        }
    }
    println!();
    println!("When the policy is on, the processes of runs started with zernel run get");
    println!("the CPU first when the machine is busy, and the rest of the machine keeps");
    println!("a share of it. Whether that makes a run faster depends on the run and on");
    println!("what else the machine is doing.");
    if matches!(kernel, Kernel::Idle) {
        println!();
        println!("Switch it on with: zernel sched on");
    }
    Ok(())
}

async fn switch(on: bool) -> Result<()> {
    let kernel = Kernel::read();
    if on {
        match &kernel {
            Kernel::Unsupported => bail!(
                "this kernel ({}) has no sched_ext, so the policy cannot run on it. \
                 Zernel's own images start a kernel that has it.",
                kernel_release()
            ),
            Kernel::Running(ops) if !kernel.is_zernel_policy() => {
                bail!("another sched_ext scheduler runs ({ops}). Stop it first.")
            }
            _ => {}
        }
    }

    // systemctl asks for an administrator's password itself when it needs
    // one, on this terminal or in a window of the desktop.
    let verb = if on { "enable" } else { "disable" };
    let status = std::process::Command::new("systemctl")
        .args([verb, "--now", SERVICE])
        .status()
        .context("cannot run systemctl")?;
    if !status.success() {
        // Without a terminal (ssh host zernel sched on, a script) systemctl
        // cannot ask for a password and only says authentication failed.
        let root = std::process::Command::new("id")
            .arg("-u")
            .output()
            .is_ok_and(|o| String::from_utf8_lossy(&o.stdout).trim() == "0");
        if !root {
            bail!(
                "systemctl {verb} --now {SERVICE} failed. Switching the policy takes an \
                 administrator: run it again as sudo zernel sched {}",
                if on { "on" } else { "off" }
            );
        }
        bail!("systemctl {verb} --now {SERVICE} failed");
    }

    // The scheduler takes a moment to load. Look until it is in or out.
    let mut now = Kernel::read();
    for _ in 0..40 {
        if now.is_zernel_policy() == on {
            break;
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
        now = Kernel::read();
    }
    if now.is_zernel_policy() != on {
        if on {
            bail!(
                "the service started, but the kernel has not taken the scheduler. \
                 See: journalctl -u {SERVICE}"
            );
        }
        bail!(
            "the service stopped, but a sched_ext scheduler still runs. See: zernel sched status"
        );
    }
    if on {
        println!("The policy is on: runs started with zernel run get the CPU first when the machine is busy.");
    } else {
        println!("The policy is off: the kernel's own scheduler is in charge.");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_kernel_state_is_read_from_sysfs() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(
            Kernel::read_from(&dir.path().join("none")),
            Kernel::Unsupported
        );
        std::fs::write(dir.path().join("state"), "disabled\n").unwrap();
        assert_eq!(Kernel::read_from(dir.path()), Kernel::Idle);
        assert!(!Kernel::read_from(dir.path()).is_zernel_policy());
        std::fs::write(dir.path().join("state"), "enabled\n").unwrap();
        std::fs::create_dir(dir.path().join("root")).unwrap();
        std::fs::write(dir.path().join("root/ops"), "layered_1.1.5_x86_64\n").unwrap();
        assert!(Kernel::read_from(dir.path()).is_zernel_policy());
        std::fs::write(dir.path().join("root/ops"), "rusty_1.0\n").unwrap();
        assert!(!Kernel::read_from(dir.path()).is_zernel_policy());
    }

    #[test]
    fn a_scope_name_is_what_the_layers_match() {
        let layers: serde_json::Value =
            serde_json::from_str(include_str!("../../../zernel-scheduler/layers.json")).unwrap();
        // scx_layered matches the regex against the scope's whole cgroup
        // path, as systemd makes it for a user's scope.
        let pattern = layers[0]["matches"][0][0]["CgroupRegex"].as_str().unwrap();
        let unit = scope_unit("exp-20261213-153000-abcd1234");
        assert_eq!(unit, "zernel-run-exp-20261213-153000-abcd1234");
        let path = format!(
            "/sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/app.slice/{unit}.scope"
        );
        assert!(regex::Regex::new(pattern).unwrap().is_match(&path));
        assert!(!regex::Regex::new(pattern)
            .unwrap()
            .is_match("/sys/fs/cgroup/user.slice/user-1000.slice/session-3.scope"));
    }
}
