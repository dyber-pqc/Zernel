// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! What Zernel knows of each machine: its settings in ~/.ssh/config, what
//! the last check found there, and the one setting of Zernel's own, the
//! Python a run is started with.
//!
//! ```text
//! ~/.zernel/machines/<name>.json
//! {"schema":1,"python":"python3","checked":{"at":"...","reachable":true,"kex":"mlkem768x25519-sha256",...}}
//! ```
//!
//! A host key is trusted in two steps, as ssh itself does it when it asks
//! in a terminal: `host_key` shows the key the machine offers, without
//! logging in and without trusting it; `trust` asks for that key again and
//! adds it to ~/.ssh/known_hosts only when it is the one that was shown.

use super::config;
use super::kex;
use super::ssh::{self, quote, Connection, Failure, Resolved};
use crate::experiments::tracker;
use anyhow::{bail, Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

pub const SCHEMA: u32 = 1;
/// The Python a run starts with when none was set for the machine.
pub const DEFAULT_PYTHON: &str = "python3";

/// What a check found on a machine.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Checked {
    pub at: Option<DateTime<Utc>>,
    pub reachable: bool,
    /// Why it could not be used, when it could not: see `ssh::Failure`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub problem: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub problem_code: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kex: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub os: Option<String>,
    /// The version of the Python runs start with, where it was found.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub python_version: Option<String>,
    #[serde(default)]
    pub python_missing: bool,
    #[serde(default)]
    pub rsync: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpus: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_mib: Option<u64>,
    /// Each NVIDIA GPU as nvidia-smi names it, with its memory.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gpus: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct Kept {
    schema: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    python: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    checked: Option<Checked>,
}

fn kept_path(name: &str) -> PathBuf {
    tracker::zernel_dir()
        .join("machines")
        .join(format!("{name}.json"))
}

fn read_kept(name: &str) -> Kept {
    std::fs::read_to_string(kept_path(name))
        .ok()
        .and_then(|text| serde_json::from_str::<Kept>(&text).ok())
        .filter(|kept| kept.schema == SCHEMA)
        .unwrap_or(Kept {
            schema: SCHEMA,
            ..Kept::default()
        })
}

fn write_kept(name: &str, kept: &Kept) -> Result<()> {
    let path = kept_path(name);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&path, serde_json::to_string(kept)?)
        .with_context(|| format!("cannot write {}", path.display()))
}

/// The Python runs on `name` start with.
pub fn python_of(name: &str) -> String {
    read_kept(name)
        .python
        .unwrap_or_else(|| DEFAULT_PYTHON.to_string())
}

/// A Python is a command name or a path, and nothing a shell would read
/// otherwise.
pub fn valid_python(python: &str) -> bool {
    !python.is_empty()
        && python.len() <= 256
        && !python.starts_with('-')
        && python
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '/' | '~' | '+'))
}

pub fn set_python(name: &str, python: &str) -> Result<()> {
    if !ssh::valid_name(name) {
        bail!("not a machine name: {name:?}");
    }
    if !valid_python(python) {
        bail!("not a Python command or path: {python:?}");
    }
    let mut kept = read_kept(name);
    kept.python = Some(python.to_string());
    write_kept(name, &kept)
}

pub fn last_checked(name: &str) -> Option<Checked> {
    read_kept(name).checked
}

pub(crate) fn remember(name: &str, checked: &Checked) {
    let mut kept = read_kept(name);
    kept.checked = Some(checked.clone());
    let _ = write_kept(name, &kept);
}

/// A machine as `zernel machine list --json` gives it.
#[derive(Debug, Serialize)]
pub struct Machine {
    pub name: String,
    #[serde(flatten)]
    pub resolved: Option<Resolved>,
    pub address: Option<String>,
    pub python: String,
    pub checked: Option<Checked>,
    /// The exchange of the last check in words, and whether it is
    /// post-quantum.
    pub kex_label: Option<String>,
    pub post_quantum: Option<bool>,
}

pub async fn describe(name: &str) -> Machine {
    let resolved = ssh::resolve(name).await.ok();
    let checked = last_checked(name);
    let kex = checked.as_ref().and_then(|c| c.kex.clone());
    Machine {
        name: name.to_string(),
        address: resolved.as_ref().map(Resolved::address),
        resolved,
        python: python_of(name),
        kex_label: kex.as_deref().map(kex::describe),
        post_quantum: kex.as_deref().map(kex::post_quantum),
        checked,
    }
}

/// The machines of ~/.ssh/config with what Zernel knows of them.
pub async fn list() -> Vec<Machine> {
    let mut machines = Vec::new();
    for name in config::machines() {
        machines.push(describe(&name).await);
    }
    machines
}

/// What the probe asks of a machine. `python` is quoted.
fn probe_script(python: &str) -> String {
    format!(
        r#"echo "system $(uname -sm 2>/dev/null)"
if [ -r /etc/os-release ]; then ( . /etc/os-release 2>/dev/null; echo "os ${{PRETTY_NAME:-}}" ); fi
p={python}
case "$p" in "~/"*) p="$HOME/${{p#\~/}}" ;; esac
if command -v "$p" >/dev/null 2>&1; then echo "python $("$p" -c 'import sys; print(sys.version.split()[0])' 2>/dev/null)"; else echo "python-missing"; fi
command -v rsync >/dev/null 2>&1 && echo "rsync yes"
command -v setsid >/dev/null 2>&1 && echo "setsid yes"
echo "cpus $(getconf _NPROCESSORS_ONLN 2>/dev/null)"
awk '/^MemTotal:/ {{ print "memory_kib " $2 }}' /proc/meminfo 2>/dev/null
echo "clk_tck $(getconf CLK_TCK 2>/dev/null)"
echo "page_size $(getconf PAGESIZE 2>/dev/null)"
if command -v nvidia-smi >/dev/null 2>&1; then nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/gpu /'; fi
exit 0
"#,
        python = quote(python)
    )
}

/// What the probe found, beside the things only a run needs.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Probe {
    pub checked: Checked,
    pub setsid: bool,
    pub clk_tck: Option<f64>,
    pub page_size: Option<f64>,
}

pub fn parse_probe(text: &str) -> Probe {
    let mut probe = Probe::default();
    let checked = &mut probe.checked;
    for line in text.lines() {
        let (key, value) = line.split_once(' ').unwrap_or((line, ""));
        let value = value.trim();
        let text = (!value.is_empty()).then(|| value.to_string());
        match key {
            "system" => checked.system = text,
            "os" => checked.os = text,
            "python" => checked.python_version = text,
            "python-missing" => checked.python_missing = true,
            "rsync" => checked.rsync = true,
            "setsid" => probe.setsid = true,
            "cpus" => checked.cpus = value.parse().ok(),
            "memory_kib" => checked.memory_mib = value.parse::<u64>().ok().map(|kib| kib / 1024),
            "clk_tck" => probe.clk_tck = value.parse().ok().filter(|v: &f64| *v > 0.0),
            "page_size" => probe.page_size = value.parse().ok().filter(|v: &f64| *v > 0.0),
            "gpu" if !value.is_empty() => checked.gpus.push(value.to_string()),
            _ => {}
        }
    }
    probe
}

/// Looks at a machine through an open connection.
pub async fn probe(connection: &Connection, python: &str) -> Result<Probe> {
    let answer = connection
        .run(&probe_script(python), ssh::COMMAND_TIME)
        .await?;
    if !answer.ok() {
        bail!(
            "the machine did not answer the check ({})",
            answer.stderr.lines().last().unwrap_or("no reason given")
        );
    }
    let mut probe = parse_probe(&answer.stdout);
    probe.checked.reachable = true;
    probe.checked.at = Some(Utc::now());
    probe.checked.kex = connection.seen.kex.clone();
    probe.checked.host_key = connection.seen.host_key.clone();
    Ok(probe)
}

/// Connects to a machine, looks at it and keeps what was found. A machine
/// that cannot be used is a result, not an error: the reason is in it.
pub async fn check(name: &str) -> Result<Checked> {
    let resolved = ssh::resolve(name).await?;
    let python = python_of(name);
    let checked = match Connection::open(name, false).await {
        Ok(connection) => match probe(&connection, &python).await {
            Ok(probe) => probe.checked,
            Err(e) => Checked {
                at: Some(Utc::now()),
                reachable: true,
                problem: Some(e.to_string()),
                problem_code: Some("other".into()),
                kex: connection.seen.kex.clone(),
                host_key: connection.seen.host_key.clone(),
                ..Checked::default()
            },
        },
        Err(failure) => {
            let offered = match &failure {
                Failure::UnknownHostKey { offered } | Failure::ChangedHostKey { offered } => {
                    offered.clone()
                }
                _ => None,
            };
            Checked {
                at: Some(Utc::now()),
                reachable: false,
                problem: Some(failure.explain(name, Some(&resolved))),
                problem_code: Some(failure.code().into()),
                host_key: offered,
                ..Checked::default()
            }
        }
    };
    remember(name, &checked);
    Ok(checked)
}

// ------------------------------------------------------------- host keys

/// A host key the machine offers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HostKey {
    /// "SHA256:...", as ssh shows fingerprints.
    pub fingerprint: String,
    /// ED25519, ECDSA, RSA.
    pub kind: String,
    /// The line known_hosts would get.
    #[serde(skip)]
    line: String,
}

/// What `ssh-keygen -l -f` printed: "256 SHA256:x name (ED25519)".
pub fn parse_fingerprint(text: &str) -> Option<(String, String)> {
    let line = text.lines().find(|line| line.contains("SHA256:"))?;
    let fingerprint = line
        .split_whitespace()
        .find(|word| word.starts_with("SHA256:"))?
        .to_string();
    let kind = line
        .rsplit_once('(')
        .and_then(|(_, rest)| rest.split_once(')'))
        .map(|(kind, _)| kind.to_string())
        .unwrap_or_default();
    Some((fingerprint, kind))
}

/// Asks the machine for its host key without trusting it and without
/// logging in: ssh takes the key into a file of its own and then offers no
/// way of logging in at all, so nothing of the user's reaches the machine.
async fn offered_key(name: &str) -> Result<HostKey> {
    let folder = std::env::temp_dir().join(format!(
        "zernel-hostkey-{}",
        &uuid::Uuid::new_v4().simple().to_string()[..10]
    ));
    std::fs::create_dir(&folder)?;
    let file = folder.join("known_hosts");
    let result = async {
        let output = tokio::process::Command::new("ssh")
            .arg("-o")
            .arg(format!("UserKnownHostsFile={}", file.display()))
            .args([
                "-o",
                "GlobalKnownHostsFile=/dev/null",
                "-o",
                "StrictHostKeyChecking=accept-new",
                "-o",
                "UpdateHostKeys=no",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=20",
                "-o",
                "PubkeyAuthentication=no",
                "-o",
                "PasswordAuthentication=no",
                "-o",
                "KbdInteractiveAuthentication=no",
                "-o",
                "GSSAPIAuthentication=no",
                "-o",
                "HostbasedAuthentication=no",
                "-o",
                "IdentityAgent=none",
                "-o",
                "ControlMaster=no",
                "-o",
                "ControlPath=none",
                "-o",
                "RemoteCommand=none",
                "-o",
                "ClearAllForwardings=yes",
                "-T",
                "--",
                name,
                "true",
            ])
            .stdin(Stdio::null())
            .output()
            .await
            .context("ssh could not be started")?;
        let line = std::fs::read_to_string(&file).unwrap_or_default();
        let line = line
            .lines()
            .find(|l| !l.trim().is_empty())
            .map(str::to_string);
        let Some(line) = line else {
            let said = String::from_utf8_lossy(&output.stderr);
            let failure = ssh::read_failure(&said);
            bail!("{}", failure.explain(name, None));
        };
        let listed = std::process::Command::new("ssh-keygen")
            .arg("-l")
            .arg("-f")
            .arg(&file)
            .output()
            .context("ssh-keygen could not be started")?;
        let Some((fingerprint, kind)) = parse_fingerprint(&String::from_utf8_lossy(&listed.stdout))
        else {
            bail!("the key the machine offered could not be read");
        };
        Ok(HostKey {
            fingerprint,
            kind,
            line,
        })
    }
    .await;
    let _ = std::fs::remove_dir_all(&folder);
    result
}

/// True when ~/.ssh/known_hosts holds a key for the machine already.
fn known(resolved: &Resolved) -> bool {
    let file = config::ssh_folder().join("known_hosts");
    if !file.exists() {
        return false;
    }
    std::process::Command::new("ssh-keygen")
        .arg("-F")
        .arg(resolved.known_hosts_name())
        .arg("-f")
        .arg(&file)
        .stdin(Stdio::null())
        .output()
        .is_ok_and(|output| output.status.success() && !output.stdout.is_empty())
}

#[derive(Debug, Serialize)]
pub struct HostKeyReport {
    pub name: String,
    pub address: String,
    /// True when ssh knows a key for the machine already.
    pub known: bool,
    pub key: HostKey,
}

/// The host key a machine offers, and whether ssh knows one for it.
pub async fn host_key(name: &str) -> Result<HostKeyReport> {
    let resolved = ssh::resolve(name).await?;
    let key = offered_key(name).await?;
    Ok(HostKeyReport {
        name: name.to_string(),
        address: resolved.address(),
        known: known(&resolved),
        key,
    })
}

/// Adds the machine's host key to ~/.ssh/known_hosts, when the machine
/// offers the one with `fingerprint` and ssh knows none for it yet.
pub async fn trust(name: &str, fingerprint: &str) -> Result<HostKey> {
    let resolved = ssh::resolve(name).await?;
    if known(&resolved) {
        bail!(
            "ssh knows a host key for {name} ({}) already. If the machine's key has changed, \
             ask whoever runs it why, and remove the old one with ssh-keygen -R '{}' before \
             trusting a new one.",
            resolved.address(),
            resolved.known_hosts_name()
        );
    }
    let key = offered_key(name).await?;
    if key.fingerprint != fingerprint.trim() {
        bail!(
            "{name} now offers the key {} ({}), not the one given ({}). Nothing was trusted.",
            key.fingerprint,
            key.kind,
            fingerprint.trim()
        );
    }
    let folder = config::ssh_folder();
    std::fs::create_dir_all(&folder)?;
    let path = folder.join("known_hosts");
    let before = std::fs::read_to_string(&path).unwrap_or_default();
    let mut text = String::new();
    if !before.is_empty() && !before.ends_with('\n') {
        text.push('\n');
    }
    text.push_str(key.line.trim_end());
    text.push('\n');
    use std::io::Write;
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .and_then(|mut file| file.write_all(text.as_bytes()))
        .with_context(|| format!("cannot write {}", path.display()))?;
    Ok(key)
}

/// How long `check` takes at most for one machine, connection included.
pub const CHECK_TIME: Duration = Duration::from_secs(90);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_probe_is_read_line_by_line() {
        let text = "system Linux x86_64\nos Debian GNU/Linux 13 (trixie)\npython 3.13.5\nrsync yes\nsetsid yes\n\
cpus 32\nmemory_kib 263856512\nclk_tck 100\npage_size 4096\ngpu NVIDIA A100-SXM4-80GB, 81920 MiB\ngpu NVIDIA A100-SXM4-80GB, 81920 MiB\n";
        let probe = parse_probe(text);
        assert_eq!(probe.checked.system.as_deref(), Some("Linux x86_64"));
        assert_eq!(
            probe.checked.os.as_deref(),
            Some("Debian GNU/Linux 13 (trixie)")
        );
        assert_eq!(probe.checked.python_version.as_deref(), Some("3.13.5"));
        assert!(probe.checked.rsync && probe.setsid && !probe.checked.python_missing);
        assert_eq!(probe.checked.cpus, Some(32));
        assert_eq!(probe.checked.memory_mib, Some(257672));
        assert_eq!(probe.clk_tck, Some(100.0));
        assert_eq!(probe.page_size, Some(4096.0));
        assert_eq!(probe.checked.gpus.len(), 2);

        let bare = parse_probe("system Linux aarch64\nos \npython-missing\ncpus \nclk_tck \n");
        assert!(bare.checked.python_missing);
        assert_eq!(bare.checked.os, None);
        assert_eq!(bare.checked.cpus, None);
        assert_eq!(bare.clk_tck, None);
        assert!(bare.checked.gpus.is_empty() && !bare.checked.rsync);
    }

    #[test]
    fn the_probe_script_quotes_the_python() {
        let script = probe_script("/opt/my env/bin/python");
        assert!(script.contains("p='/opt/my env/bin/python'"));
    }

    #[test]
    fn fingerprints_are_read_from_ssh_keygen() {
        let text = "256 SHA256:Qm9vZ3VzIGZpbmdlcnByaW50 |1|abc=|def= (ED25519)\n";
        assert_eq!(
            parse_fingerprint(text),
            Some(("SHA256:Qm9vZ3VzIGZpbmdlcnByaW50".into(), "ED25519".into()))
        );
        assert_eq!(parse_fingerprint("nothing here"), None);
    }

    #[test]
    fn pythons_are_commands_or_paths() {
        assert!(valid_python("python3"));
        assert!(valid_python("/opt/conda/envs/train/bin/python"));
        assert!(valid_python("~/venvs/t/bin/python3.12"));
        assert!(!valid_python("python3; reboot"));
        assert!(!valid_python("-c"));
        assert!(!valid_python("a b"));
        assert!(!valid_python(""));
    }
}
