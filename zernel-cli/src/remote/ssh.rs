// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! The system's `ssh`, with what Zernel insists on.
//!
//! - **Known host keys only.** Every connection is made with
//!   `StrictHostKeyChecking=yes`: a machine whose host key ssh does not
//!   know is refused, and so is one whose key has changed. A new key is
//!   taken only by `zernel machine trust`, with the fingerprint its owner
//!   was shown (see `machines`).
//! - **No remote shell sees anything unquoted.** A command is a script
//!   given to `sh -s` on the standard input, so the login shell of the
//!   machine only ever reads `sh -s`, and every word in the script that
//!   came from someone is quoted by `quote`.
//! - **One connection.** `Connection::open` starts a master connection
//!   (ControlMaster) that every command of a run goes through: one login,
//!   one key exchange, and the place the key exchange is read from.
//!
//! Forwarding of the agent, of ports and of X11 is off for these
//! connections, whatever ~/.ssh/config says: a training machine has no
//! need of them.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;
use tokio::io::AsyncWriteExt;
use tokio::process::{Child, Command};

/// How long a short command over an open connection may take.
pub const COMMAND_TIME: Duration = Duration::from_secs(60);
/// The debug log of a master connection is cut back when it grows past this.
const LOG_LIMIT: u64 = 512 * 1024;

/// True for a machine name that may be given to ssh as a destination: the
/// name of a Host entry, never something ssh could take for an option or a
/// shell for a command.
pub fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && !name.starts_with(['-', '.'])
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

/// A word for a POSIX shell that reaches the program as it is, whatever it
/// holds.
pub fn quote(word: &str) -> String {
    let plain = !word.is_empty()
        && word.chars().all(|c| {
            c.is_ascii_alphanumeric()
                || matches!(c, '.' | '_' | '-' | '/' | ':' | ',' | '+' | '@' | '=')
        })
        && !word.starts_with('=');
    if plain {
        word.to_string()
    } else {
        format!("'{}'", word.replace('\'', "'\\''"))
    }
}

/// What ~/.ssh/config makes of a machine, as `ssh -G` prints it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Resolved {
    pub host: String,
    pub user: Option<String>,
    pub port: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub proxy_jump: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_key_alias: Option<String>,
}

impl Resolved {
    /// user@host, with the port when it is not 22.
    pub fn address(&self) -> String {
        let mut text = match &self.user {
            Some(user) => format!("{user}@{}", self.host),
            None => self.host.clone(),
        };
        if self.port != 22 {
            text.push_str(&format!(":{}", self.port));
        }
        text
    }

    /// The name known_hosts gives the machine.
    pub fn known_hosts_name(&self) -> String {
        let host = self.host_key_alias.as_deref().unwrap_or(&self.host);
        if self.port == 22 {
            host.to_string()
        } else {
            format!("[{host}]:{}", self.port)
        }
    }
}

/// Reads what `ssh -G` printed: one setting a line, the name first.
pub fn parse_settings(text: &str) -> Resolved {
    let mut resolved = Resolved {
        port: 22,
        ..Resolved::default()
    };
    for line in text.lines() {
        let Some((key, value)) = line.trim().split_once(' ') else {
            continue;
        };
        let value = value.trim();
        match key.to_ascii_lowercase().as_str() {
            "hostname" => resolved.host = value.to_string(),
            "user" => resolved.user = Some(value.to_string()),
            "port" => resolved.port = value.parse().unwrap_or(22),
            "proxyjump" if value != "none" => resolved.proxy_jump = Some(value.to_string()),
            "hostkeyalias" if value != "none" => resolved.host_key_alias = Some(value.to_string()),
            _ => {}
        }
    }
    resolved
}

/// What ~/.ssh/config makes of a machine. Nothing is connected to.
pub async fn resolve(name: &str) -> Result<Resolved> {
    if !valid_name(name) {
        bail!("not a machine name: {name:?}");
    }
    let output = Command::new("ssh")
        .args(["-G", "--", name])
        .stdin(Stdio::null())
        .output()
        .await
        .context("ssh could not be started. Zernel reaches machines with the system's ssh (openssh-client)")?;
    if !output.status.success() {
        let said = String::from_utf8_lossy(&output.stderr);
        bail!(
            "ssh cannot read the settings of {name}: {}",
            said.lines().last().unwrap_or("no reason given")
        );
    }
    let resolved = parse_settings(&String::from_utf8_lossy(&output.stdout));
    if resolved.host.is_empty() {
        bail!("ssh gives no host name for {name}");
    }
    Ok(resolved)
}

/// Why a connection was not made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    /// ssh does not know the machine's host key. `offered` is the key the
    /// machine showed, as "<type> SHA256:<fingerprint>", where ssh said.
    UnknownHostKey {
        offered: Option<String>,
    },
    /// The machine shows a host key other than the one ssh knows.
    ChangedHostKey {
        offered: Option<String>,
    },
    /// The machine took none of the ways of logging in that were offered.
    LoginRefused(String),
    /// The machine could not be reached.
    Unreachable(String),
    Other(String),
}

impl Failure {
    /// A short name for other programs.
    pub fn code(&self) -> &'static str {
        match self {
            Failure::UnknownHostKey { .. } => "unknown-host-key",
            Failure::ChangedHostKey { .. } => "changed-host-key",
            Failure::LoginRefused(_) => "login-refused",
            Failure::Unreachable(_) => "unreachable",
            Failure::Other(_) => "other",
        }
    }

    /// What happened and what to do, for a person.
    pub fn explain(&self, name: &str, resolved: Option<&Resolved>) -> String {
        match self {
            Failure::UnknownHostKey { offered } => format!(
                "ssh does not know the host key of {name} yet, so Zernel does not connect to it.{} \
                 Check the fingerprint with whoever runs the machine, then trust it: \
                 zernel machine trust {name} --fingerprint <fingerprint>. \
                 zernel machine host-key {name} shows it.",
                offered
                    .as_ref()
                    .map(|key| format!(" It shows the key {key}."))
                    .unwrap_or_default()
            ),
            Failure::ChangedHostKey { offered } => format!(
                "{name} shows a host key other than the one ssh knows for it{}. Someone may be \
                 between this computer and the machine, or the machine was set up again. Zernel \
                 does not connect. Ask whoever runs it. If the change is expected, remove the old \
                 key with ssh-keygen -R '{}' and trust the new one.",
                offered
                    .as_ref()
                    .map(|key| format!(" ({key})"))
                    .unwrap_or_default(),
                resolved
                    .map(Resolved::known_hosts_name)
                    .unwrap_or_else(|| name.to_string())
            ),
            Failure::LoginRefused(detail) => format!(
                "{name} did not accept the login ({detail}). Zernel logs in with the keys and the \
                 agent ssh uses: check that ssh {name} works in a terminal."
            ),
            Failure::Unreachable(detail) => format!("{name} could not be reached: {detail}"),
            Failure::Other(detail) => format!("ssh to {name} failed: {detail}"),
        }
    }
}

impl std::fmt::Display for Failure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.explain("the machine", None))
    }
}

impl std::error::Error for Failure {}

/// What a connection was made with, read from ssh's own log.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Seen {
    /// The key exchange, as ssh names it: see `kex`.
    pub kex: Option<String>,
    /// The machine's host key, as "<type> SHA256:<fingerprint>".
    pub host_key: Option<String>,
}

/// Reads the key exchange and the host key from what `ssh -v` wrote.
pub fn read_seen(log: &str) -> Seen {
    let mut seen = Seen::default();
    for line in log.lines() {
        let line = line.trim();
        if let Some(name) = line.strip_prefix("debug1: kex: algorithm: ") {
            seen.kex = Some(name.trim().to_string());
        } else if let Some(key) = line.strip_prefix("debug1: Server host key: ") {
            seen.host_key = Some(key.trim().to_string());
        }
    }
    seen
}

/// Why ssh stopped, from what it wrote.
pub fn read_failure(log: &str) -> Failure {
    let offered = read_seen(log).host_key;
    if log.contains("REMOTE HOST IDENTIFICATION HAS CHANGED")
        || log.contains("has changed and you have requested strict checking")
    {
        return Failure::ChangedHostKey { offered };
    }
    if log.contains("Host key verification failed") || log.contains("host key is known for") {
        return Failure::UnknownHostKey { offered };
    }
    let said: Vec<&str> = log
        .lines()
        .map(str::trim)
        .filter(|line| {
            !line.is_empty() && !line.starts_with("debug") && !line.starts_with("OpenSSH_")
        })
        .collect();
    if let Some(line) = said
        .iter()
        .rev()
        .find(|line| line.contains("Permission denied"))
    {
        return Failure::LoginRefused(
            line.rsplit_once("Permission denied")
                .map(|(_, rest)| format!("permission denied{}", rest.trim_end_matches('.')))
                .unwrap_or_else(|| line.to_string()),
        );
    }
    let unreachable = [
        "Could not resolve hostname",
        "Connection refused",
        "Connection timed out",
        "timed out",
        "No route to host",
        "Network is unreachable",
        "Connection closed by",
        "Connection reset",
    ];
    if let Some(line) = said
        .iter()
        .rev()
        .find(|line| unreachable.iter().any(|known| line.contains(known)))
    {
        return Failure::Unreachable(line.trim_start_matches("ssh: ").to_string());
    }
    Failure::Other(
        said.last()
            .map(|line| line.trim_start_matches("ssh: ").to_string())
            .unwrap_or_else(|| "ssh stopped without saying why".to_string()),
    )
}

/// Options every connection is made with. See the top of this file.
const INSISTED: [&str; 19] = [
    "-o",
    "StrictHostKeyChecking=yes",
    "-o",
    "ConnectTimeout=20",
    "-o",
    "ServerAliveInterval=15",
    "-o",
    "ServerAliveCountMax=4",
    "-o",
    "ClearAllForwardings=yes",
    "-o",
    "ForwardAgent=no",
    "-o",
    "ForwardX11=no",
    "-o",
    "PermitLocalCommand=no",
    "-o",
    "RemoteCommand=none",
    "-T",
];

/// Where the sockets and logs of connections are: a folder only this user
/// can enter, in memory where the system has one for it.
fn runtime_folder() -> std::io::Result<PathBuf> {
    let base = std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .filter(|dir| dir.is_dir())
        .map(|dir| dir.join("zernel-ssh"))
        .unwrap_or_else(|| std::env::temp_dir().join(format!("zernel-ssh-{}", user_id())));
    std::fs::create_dir_all(&base)?;
    private(&base)?;
    let folder = base.join(&uuid::Uuid::new_v4().simple().to_string()[..10]);
    std::fs::create_dir(&folder)?;
    private(&folder)?;
    Ok(folder)
}

#[cfg(unix)]
fn user_id() -> u32 {
    // SAFETY: getuid has no failure and no other effect.
    unsafe { libc::getuid() }
}

#[cfg(not(unix))]
fn user_id() -> u32 {
    0
}

#[cfg(unix)]
fn private(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700))
}

#[cfg(not(unix))]
fn private(_path: &Path) -> std::io::Result<()> {
    Ok(())
}

/// What a command over a connection printed, and how it ended.
#[derive(Debug)]
pub struct Answer {
    /// The exit code; 255 is ssh's own for a lost connection.
    pub code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
}

impl Answer {
    pub fn ok(&self) -> bool {
        self.code == Some(0)
    }
}

/// A master connection to a machine, closed when dropped.
pub struct Connection {
    pub name: String,
    pub seen: Seen,
    folder: PathBuf,
    socket: PathBuf,
    log: PathBuf,
    closed: std::sync::atomic::AtomicBool,
}

impl Connection {
    /// Logs in to `name`. `interactive`: ssh may ask in the terminal for
    /// the passphrase of a key or a password. Otherwise only keys that need
    /// no question (an agent, a key without a passphrase) are tried.
    pub async fn open(name: &str, interactive: bool) -> std::result::Result<Self, Failure> {
        if !valid_name(name) {
            return Err(Failure::Other(format!("not a machine name: {name:?}")));
        }
        let folder = runtime_folder().map_err(|e| {
            Failure::Other(format!("no folder for the connection could be made: {e}"))
        })?;
        let socket = folder.join("s");
        let log = folder.join("log");
        let mut command = Command::new("ssh");
        // -f: into the background once logged in. -N: no command of its
        // own. -v and -E: the key exchange is read from the log.
        command
            .args(["-M", "-N", "-f", "-v"])
            .arg("-S")
            .arg(&socket)
            .arg("-E")
            .arg(&log)
            .args(INSISTED)
            // A master nobody uses any more ends by itself: when zernel is
            // killed, it is not left behind for ever.
            .args(["-o", "ControlPersist=60"]);
        if !interactive {
            command.args(["-o", "BatchMode=yes"]);
        }
        command.arg("--").arg(name);
        // Nothing is read from the pipes of a master: it outlives this call
        // and would hold them open.
        command
            .stdin(if interactive {
                Stdio::inherit()
            } else {
                Stdio::null()
            })
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let status = command.status().await;
        let written = std::fs::read_to_string(&log).unwrap_or_default();
        match status {
            Ok(status) if status.success() && socket.exists() => {
                let seen = read_seen(&written);
                let _ = std::fs::File::create(&log);
                Ok(Connection {
                    name: name.to_string(),
                    seen,
                    folder,
                    socket,
                    log,
                    closed: std::sync::atomic::AtomicBool::new(false),
                })
            }
            Ok(_) => {
                let _ = std::fs::remove_dir_all(&folder);
                Err(read_failure(&written))
            }
            Err(e) => {
                let _ = std::fs::remove_dir_all(&folder);
                Err(Failure::Other(format!(
                    "ssh could not be started ({e}). Zernel reaches machines with the system's ssh (openssh-client)"
                )))
            }
        }
    }

    /// A command that goes through the master connection.
    fn client(&self) -> Command {
        // The log of the master grows a little with every command.
        if std::fs::metadata(&self.log).is_ok_and(|m| m.len() > LOG_LIMIT) {
            let _ = std::fs::File::create(&self.log);
        }
        let mut command = Command::new("ssh");
        command
            .arg("-S")
            .arg(&self.socket)
            .args(["-o", "ControlMaster=no", "-o", "BatchMode=yes"])
            .args(INSISTED)
            .args(["-q", "--"])
            .arg(&self.name)
            .args(["sh", "-s"]);
        // Out of the terminal's process group: a Ctrl+C reaches zernel,
        // which then stops the script over these, not these first.
        #[cfg(unix)]
        command.process_group(0);
        command
    }

    /// Starts `script` on the machine, with its output to be read as it
    /// comes. The script is given on the standard input, which is closed
    /// after it.
    pub async fn start(&self, script: &str) -> Result<Child> {
        let mut child = self
            .client()
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .context("ssh could not be started")?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(script.as_bytes()).await?;
            stdin.shutdown().await?;
        }
        Ok(child)
    }

    /// Runs `script` on the machine and waits at most `limit` for it.
    pub async fn run(&self, script: &str, limit: Duration) -> Result<Answer> {
        let child = self.start(script).await?;
        let output = tokio::time::timeout(limit, child.wait_with_output())
            .await
            .context("the machine did not answer in time")??;
        Ok(Answer {
            code: output.status.code(),
            stdout: String::from_utf8_lossy(&output.stdout).to_string(),
            stderr: String::from_utf8_lossy(&output.stderr).to_string(),
        })
    }

    /// The arguments of a plain `ssh` through this connection, up to and
    /// with the machine's name; a command that follows them is read by the
    /// machine's login shell, so only fixed text with plain words may.
    pub fn ssh_words(&self) -> Vec<std::ffi::OsString> {
        let mut words: Vec<std::ffi::OsString> = vec!["-S".into(), self.socket.clone().into()];
        words.extend(
            ["-o", "ControlMaster=no", "-o", "BatchMode=yes"]
                .iter()
                .map(Into::into),
        );
        words.extend(INSISTED.iter().map(Into::into));
        words.extend(["-q", "--"].iter().map(Into::into));
        words.push(self.name.clone().into());
        words
    }

    /// The command rsync is to reach the machine with: through this
    /// connection, with the same rules.
    pub fn rsync_shell(&self) -> String {
        let mut words = vec![
            "ssh".to_string(),
            "-S".to_string(),
            quote(&self.socket.to_string_lossy()),
            "-o".to_string(),
            "ControlMaster=no".to_string(),
            "-o".to_string(),
            "BatchMode=yes".to_string(),
        ];
        words.extend(INSISTED.iter().map(|word| word.to_string()));
        words.push("-q".to_string());
        words.join(" ")
    }

    /// True while the master connection is there.
    pub fn alive(&self) -> bool {
        std::process::Command::new("ssh")
            .arg("-S")
            .arg(&self.socket)
            .args(["-O", "check", "--"])
            .arg(&self.name)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success())
    }
}

impl Connection {
    /// Ends the master connection. Once is enough; later calls do nothing.
    pub fn close(&self) {
        if self.closed.swap(true, std::sync::atomic::Ordering::SeqCst) {
            return;
        }
        let _ = std::process::Command::new("ssh")
            .arg("-S")
            .arg(&self.socket)
            .args(["-O", "exit", "--"])
            .arg(&self.name)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
        let _ = std::fs::remove_dir_all(&self.folder);
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_plain_names_are_machine_names() {
        assert!(valid_name("gpu-box"));
        assert!(valid_name("lab.example.org"));
        assert!(valid_name("node_7"));
        assert!(!valid_name(""));
        assert!(!valid_name("-oProxyCommand=sh"));
        assert!(!valid_name(".hidden"));
        assert!(!valid_name("a b"));
        assert!(!valid_name("me@host"));
        assert!(!valid_name("host;rm"));
        assert!(!valid_name(&"a".repeat(65)));
    }

    #[test]
    fn quoted_words_reach_the_program_as_they_are() {
        assert_eq!(quote("train.py"), "train.py");
        assert_eq!(quote("--lr=0.01"), "--lr=0.01");
        assert_eq!(quote(""), "''");
        assert_eq!(quote("a b"), "'a b'");
        assert_eq!(quote("it's"), "'it'\\''s'");
        assert_eq!(quote("$(reboot)"), "'$(reboot)'");
        assert_eq!(quote("~/x"), "'~/x'");
        assert_eq!(quote("a;b"), "'a;b'");
        assert_eq!(quote("=x"), "'=x'");
    }

    #[test]
    fn quoted_words_survive_a_real_shell() {
        let words = [
            "plain",
            "two words",
            "it's",
            "$(echo no)",
            "`echo no`",
            "a\nb",
            "\\",
            "*",
            "",
        ];
        let script = format!(
            "for w in {}; do printf '[%s]' \"$w\"; done",
            words.iter().map(|w| quote(w)).collect::<Vec<_>>().join(" ")
        );
        let Ok(output) = std::process::Command::new("sh")
            .arg("-c")
            .arg(&script)
            .output()
        else {
            return; // no sh here
        };
        let expected: String = words.iter().map(|w| format!("[{w}]")).collect();
        assert_eq!(String::from_utf8_lossy(&output.stdout), expected);
    }

    #[test]
    fn settings_are_read_from_ssh_g() {
        let text =
            "host gpu\nhostname 10.0.0.5\nuser ada\nport 2222\nproxyjump none\nhostkeyalias none\n";
        let resolved = parse_settings(text);
        assert_eq!(resolved.host, "10.0.0.5");
        assert_eq!(resolved.user.as_deref(), Some("ada"));
        assert_eq!(resolved.port, 2222);
        assert_eq!(resolved.proxy_jump, None);
        assert_eq!(resolved.address(), "ada@10.0.0.5:2222");
        assert_eq!(resolved.known_hosts_name(), "[10.0.0.5]:2222");
        let jumped =
            parse_settings("hostname gpu.lab\nport 22\nproxyjump bastion\nhostkeyalias gpu\n");
        assert_eq!(jumped.proxy_jump.as_deref(), Some("bastion"));
        assert_eq!(jumped.known_hosts_name(), "gpu");
        assert_eq!(jumped.address(), "gpu.lab");
    }

    const KNOWN: &str = "OpenSSH_10.0p2 Debian-7, OpenSSL 3.5.7 9 Jun 2026\n\
debug1: kex: algorithm: mlkem768x25519-sha256\n\
debug1: kex: host key algorithm: ssh-ed25519\n\
debug1: Server host key: ssh-ed25519 SHA256:Qm9vZ3VzIGZpbmdlcnByaW50IGZvciB0ZXN0cw\n\
debug1: Host '[127.0.0.1]:2222' is known and matches the ED25519 host key.\n";

    #[test]
    fn the_exchange_and_the_host_key_are_read_from_the_log() {
        let seen = read_seen(KNOWN);
        assert_eq!(seen.kex.as_deref(), Some("mlkem768x25519-sha256"));
        assert_eq!(
            seen.host_key.as_deref(),
            Some("ssh-ed25519 SHA256:Qm9vZ3VzIGZpbmdlcnByaW50IGZvciB0ZXN0cw")
        );
    }

    #[test]
    fn failures_are_told_apart() {
        let unknown = "debug1: Server host key: ssh-ed25519 SHA256:abc\n\
No ED25519 host key is known for [127.0.0.1]:2222 and you have requested strict checking.\n\
Host key verification failed.\n";
        assert_eq!(
            read_failure(unknown),
            Failure::UnknownHostKey {
                offered: Some("ssh-ed25519 SHA256:abc".into())
            }
        );
        let changed = "@@@@@@@@\n@    WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!     @\n\
Host key for [127.0.0.1]:2222 has changed and you have requested strict checking.\n\
Host key verification failed.\n";
        assert!(matches!(
            read_failure(changed),
            Failure::ChangedHostKey { .. }
        ));
        let refused = "debug1: Next authentication method: publickey\nada@10.0.0.5: Permission denied (publickey,password).\n";
        assert_eq!(
            read_failure(refused),
            Failure::LoginRefused("permission denied (publickey,password)".into())
        );
        let away = "ssh: connect to host 10.0.0.9 port 22: Connection refused\n";
        assert_eq!(
            read_failure(away),
            Failure::Unreachable("connect to host 10.0.0.9 port 22: Connection refused".into())
        );
        let unnamed = "ssh: Could not resolve hostname nowhere: Name or service not known\n";
        assert!(matches!(read_failure(unnamed), Failure::Unreachable(_)));
        assert!(matches!(read_failure(""), Failure::Other(_)));
    }

    #[test]
    fn explanations_name_what_to_do() {
        let unknown = Failure::UnknownHostKey {
            offered: Some("ssh-ed25519 SHA256:abc".into()),
        };
        let text = unknown.explain("gpu", None);
        assert!(text.contains("SHA256:abc"));
        assert!(text.contains("zernel machine trust gpu"));
        let resolved = parse_settings("hostname 10.0.0.5\nport 2222\n");
        let changed = Failure::ChangedHostKey { offered: None }.explain("gpu", Some(&resolved));
        assert!(changed.contains("ssh-keygen -R '[10.0.0.5]:2222'"));
        for failure in [
            unknown,
            Failure::LoginRefused("x".into()),
            Failure::Unreachable("x".into()),
            Failure::Other("x".into()),
        ] {
            let text = failure.explain("gpu", Some(&resolved));
            assert!(!text.contains('\u{2014}') && !text.contains('\u{2013}'));
        }
    }
}
