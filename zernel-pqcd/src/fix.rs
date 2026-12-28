// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! The changes Zernel can make to this machine's cryptography.
//!
//! Each system fix is one small file that Zernel writes and can remove
//! again. A fix never edits a file somebody else wrote, checks the result
//! with the program concerned before it reports success, and puts things
//! back the way they were if any step fails.

use crate::scan::other::SIGN_MODELS_FIX;
use crate::scan::ssh::{
    self, drop_in_present, is_post_quantum_kex, CLIENT_DROP_IN, CLIENT_KEX_FIX, MARKER,
    SERVER_DROP_IN, SERVER_KEX_FIX,
};
use crate::system::{write_file, Host};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Scope {
    /// Changes the machine. The daemon does it, with an administrator's
    /// consent.
    System,
    /// Changes one user's own files. That user's `zernel` command does
    /// it, with that user's keys.
    User,
}

/// A fix as it is offered: what it does, what it touches, what may stop
/// working, and how to undo it.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Fix {
    pub id: String,
    /// The finding it addresses.
    pub finding: String,
    pub title: String,
    pub description: String,
    /// What it changes on the machine, line by line.
    pub changes: Vec<String>,
    /// What may stop working once it is applied.
    pub risk: String,
    pub scope: Scope,
    pub apply_command: String,
    pub revert_command: String,
    /// It is in place now. Always false for user fixes: the finding says
    /// how many models are signed.
    pub applied: bool,
}

/// What applying or reverting a fix did.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Outcome {
    pub fix: String,
    /// "apply" or "revert".
    pub action: String,
    /// False when there was nothing to do.
    pub changed: bool,
    pub message: String,
    /// What was done, in order.
    pub steps: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// There is no fix of that name.
    Unknown(String),
    /// The fix is the user's own to run, not the daemon's.
    UserScope(String),
    /// It was tried and did not work. The machine is as it was before.
    Failed(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Unknown(id) => write!(f, "there is no fix called {id}"),
            Error::UserScope(message) | Error::Failed(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for Error {}

/// The command that applies a fix. A fix to the machine needs an
/// administrator, a fix to your own files does not.
pub fn apply_command(id: &str) -> String {
    match id {
        SIGN_MODELS_FIX => "zernel pqc sign-models".to_string(),
        _ => format!("sudo zernel pqc fix {id}"),
    }
}

/// The command that takes a fix out again.
pub fn revert_command(id: &str) -> String {
    match id {
        SIGN_MODELS_FIX => "zernel pqc sign-models --remove".to_string(),
        _ => format!("sudo zernel pqc revert {id}"),
    }
}

pub fn catalog(host: &dyn Host) -> Vec<Fix> {
    vec![
        Fix {
            id: SERVER_KEX_FIX.into(),
            finding: "ssh.server.kex".into(),
            title: "SSH server: accept only post-quantum key exchange".into(),
            description: "Limits the SSH server to hybrid key exchange, ML-KEM or NTRU Prime together with X25519, so that a session recorded today cannot be decrypted later with a quantum computer.".into(),
            changes: vec![
                format!("Adds the file {SERVER_DROP_IN} with one KexAlgorithms line"),
                "Checks the configuration with sshd -t before anything is reloaded".into(),
                "Reloads the SSH server. Sessions that are open stay open".into(),
            ],
            risk: "Programs without post-quantum key exchange can no longer log in to this machine: OpenSSH before 9.0, and older releases of other SSH programs. If you manage this machine over SSH, check what you log in with first.".into(),
            scope: Scope::System,
            apply_command: apply_command(SERVER_KEX_FIX),
            revert_command: revert_command(SERVER_KEX_FIX),
            applied: drop_in_present(host, SERVER_DROP_IN),
        },
        Fix {
            id: CLIENT_KEX_FIX.into(),
            finding: "ssh.client.kex".into(),
            title: "SSH client: offer only post-quantum key exchange".into(),
            description: "Limits ssh, scp and sftp on this machine to hybrid key exchange, so that a session recorded today cannot be decrypted later with a quantum computer.".into(),
            changes: vec![
                format!("Adds the file {CLIENT_DROP_IN} with one KexAlgorithms line"),
                "Checks the result with ssh -G".into(),
            ],
            risk: "This machine can no longer log in to SSH servers without post-quantum key exchange: OpenSSH before 9.0 and many network devices. A user can still allow one such server with a KexAlgorithms line for that host in ~/.ssh/config.".into(),
            scope: Scope::System,
            apply_command: apply_command(CLIENT_KEX_FIX),
            revert_command: revert_command(CLIENT_KEX_FIX),
            applied: drop_in_present(host, CLIENT_DROP_IN),
        },
        Fix {
            id: SIGN_MODELS_FIX.into(),
            finding: "models.signatures".into(),
            title: "Models: sign the ones that have no signature".into(),
            description: "Signs every saved model that has no signature with your ML-DSA key, so that a later change to a model is noticed.".into(),
            changes: vec!["Adds a signature file beside each unsigned model in ~/.zernel/models".into()],
            risk: "None. The models themselves are not changed.".into(),
            scope: Scope::User,
            apply_command: apply_command(SIGN_MODELS_FIX),
            revert_command: revert_command(SIGN_MODELS_FIX),
            applied: false,
        },
    ]
}

pub fn apply(host: &dyn Host, id: &str) -> Result<Outcome, Error> {
    match Side::of(id)? {
        Some(side) => apply_kex(host, side),
        None => Err(user_scope(id)),
    }
}

pub fn revert(host: &dyn Host, id: &str) -> Result<Outcome, Error> {
    match Side::of(id)? {
        Some(side) => revert_kex(host, side),
        None => Err(user_scope(id)),
    }
}

/// Whether the daemon has a fix of this name to run. This touches
/// nothing, so it can be asked before anyone is asked for a password.
pub fn check(id: &str) -> Result<(), Error> {
    match Side::of(id)? {
        Some(_) => Ok(()),
        None => Err(user_scope(id)),
    }
}

fn user_scope(id: &str) -> Error {
    Error::UserScope(format!(
        "{id} works on your own files with your own key, so you run it yourself: zernel pqc {id}"
    ))
}

#[derive(Clone, Copy)]
enum Side {
    Server,
    Client,
}

impl Side {
    /// The side a fix is about. None for a fix that is not about SSH.
    fn of(id: &str) -> Result<Option<Side>, Error> {
        match id {
            SERVER_KEX_FIX => Ok(Some(Side::Server)),
            CLIENT_KEX_FIX => Ok(Some(Side::Client)),
            SIGN_MODELS_FIX => Ok(None),
            other => Err(Error::Unknown(other.to_string())),
        }
    }

    fn id(self) -> &'static str {
        match self {
            Side::Server => SERVER_KEX_FIX,
            Side::Client => CLIENT_KEX_FIX,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Side::Server => "server",
            Side::Client => "client",
        }
    }

    fn drop_in(self) -> &'static str {
        match self {
            Side::Server => SERVER_DROP_IN,
            Side::Client => CLIENT_DROP_IN,
        }
    }

    fn program(self) -> &'static str {
        match self {
            Side::Server => "/usr/sbin/sshd",
            Side::Client => "/usr/bin/ssh",
        }
    }

    /// Where a competing setting would be.
    fn main_config(self) -> &'static str {
        match self {
            Side::Server => "/etc/ssh/sshd_config",
            Side::Client => "/etc/ssh/ssh_config",
        }
    }

    fn verb(self) -> &'static str {
        match self {
            Side::Server => "accepts",
            Side::Client => "offers",
        }
    }
}

/// The settings in effect, as the program itself prints them.
fn settings(host: &dyn Host, side: Side) -> Result<String, String> {
    match side {
        Side::Server => ssh::sshd_settings(host),
        Side::Client => ssh::ssh_settings(host),
    }
}

/// Every key exchange in effect, as the program itself reports them.
fn effective_kex(host: &dyn Host, side: Side) -> Result<Vec<String>, String> {
    ssh::kex_in_effect(&settings(host, side)?)
        .ok_or_else(|| "the key exchange settings could not be read".to_string())
}

/// What is wrong with the configuration as it is on disk now, if anything.
fn config_error(host: &dyn Host, side: Side) -> Option<String> {
    match side {
        Side::Server => match host.run("sshd", &["-t"]) {
            Some(output) if output.ok => None,
            Some(output) => Some(output.stderr.trim().to_string()),
            None => Some("sshd could not be started".to_string()),
        },
        // ssh has no separate check: reading the settings back is one.
        Side::Client => None,
    }
}

/// Make the running server use what is on disk. The client reads its
/// configuration every time it starts.
fn reload(host: &dyn Host, side: Side, steps: &mut Vec<String>) -> Result<(), String> {
    if matches!(side, Side::Client) {
        return Ok(());
    }
    if !host.exists("/run/systemd/system") {
        steps.push("The SSH server was not reloaded, because systemd is not running here. It uses the setting when it next starts.".into());
        return Ok(());
    }
    let running = host
        .run("systemctl", &["is-active", "--quiet", "ssh.service"])
        .is_some_and(|output| output.ok);
    if !running {
        steps.push("The SSH server is not running. It uses the setting when it starts.".into());
        return Ok(());
    }
    match host.run("systemctl", &["reload", "ssh.service"]) {
        Some(output) if output.ok => {
            steps.push("Reloaded the SSH server. Sessions that are open stay open.".into());
            Ok(())
        }
        Some(output) => Err(format!(
            "The SSH server could not be reloaded: {}",
            output.stderr.trim()
        )),
        None => {
            Err("The SSH server could not be reloaded: systemctl could not be started".to_string())
        }
    }
}

/// Key exchange names are letters, digits and a few signs. Anything else
/// does not go into a configuration file.
fn is_plain_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 100
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "@.+-_".contains(c))
}

fn content(side: Side, kex: &[String]) -> String {
    let list = kex.join(",");
    let id = side.id();
    let mut text = format!(
        "{MARKER}\n# Only post-quantum hybrid key exchange for the SSH {}.\n# To undo: sudo zernel pqc revert {id}\n",
        side.name()
    );
    match side {
        Side::Server => text.push_str(&format!("KexAlgorithms {list}\n")),
        Side::Client => text.push_str(&format!("Host *\n    KexAlgorithms {list}\n")),
    }
    text
}

/// Put the file back to what it was before: its old content, or nothing.
fn put_back(host: &dyn Host, path: &str, previous: Option<&str>) {
    let result = match previous {
        Some(text) => write_file(host, path, text),
        None => std::fs::remove_file(host.at(path)),
    };
    if let Err(error) = result {
        tracing::error!("could not put {path} back: {error}");
    }
}

fn apply_kex(host: &dyn Host, side: Side) -> Result<Outcome, Error> {
    let failed = |message: String| Error::Failed(message);
    let path = side.drop_in();
    let name = side.name();
    if !host.exists(side.program()) {
        return Err(failed(format!("No SSH {name} is installed.")));
    }
    let previous = host.read(path);
    if host.exists(path)
        && !previous
            .as_deref()
            .is_some_and(|text| text.starts_with(MARKER))
    {
        return Err(failed(format!(
            "{path} exists and was not written by Zernel. It was left alone."
        )));
    }
    let printed = settings(host, side).map_err(failed)?;
    // One KexAlgorithms line cannot switch this off, and switching off a
    // site's Kerberos set-up is not a change to make for them.
    if ssh::gssapi_kex_on(&printed) {
        return Err(failed(format!(
            "Key exchange through Kerberos is switched on for the SSH {name} (GSSAPIKeyExchange yes), and it has no post-quantum form. Switch it off first, then apply this fix. Nothing was changed."
        )));
    }
    let before = ssh::kex_in_effect(&printed)
        .ok_or_else(|| failed("The key exchange settings could not be read.".to_string()))?;
    let hybrids: Vec<String> = before
        .iter()
        .filter(|kex| is_post_quantum_kex(kex))
        .cloned()
        .collect();
    if hybrids.is_empty() {
        return Err(failed(
            "OpenSSH on this machine has no post-quantum key exchange. Upgrade it to 9.0 or later."
                .to_string(),
        ));
    }
    let outcome = |changed: bool, message: String, steps: Vec<String>| Outcome {
        fix: side.id().into(),
        action: "apply".into(),
        changed,
        message,
        steps,
    };
    if hybrids.len() == before.len() {
        let message = if previous.is_some() {
            "This fix is already in place. Nothing was changed.".to_string()
        } else {
            format!(
                "The SSH {name} already {} only post-quantum hybrid key exchange. Nothing was changed.",
                side.verb()
            )
        };
        return Ok(outcome(false, message, Vec::new()));
    }
    if !hybrids.iter().all(|kex| is_plain_name(kex)) {
        return Err(failed(
            "The SSH key exchange names could not be read safely. Nothing was changed.".to_string(),
        ));
    }
    let folder = host.at(path);
    if !folder.parent().is_some_and(|dir| dir.is_dir()) {
        return Err(failed(format!(
            "The folder for {path} does not exist, so this SSH configuration does not read extra files. Nothing was changed."
        )));
    }

    let mut steps = Vec::new();
    write_file(host, path, &content(side, &hybrids))
        .map_err(|error| failed(format!("{path} could not be written: {error}")))?;
    steps.push(format!("Wrote {path}"));

    if let Some(error) = config_error(host, side) {
        put_back(host, path, previous.as_deref());
        return Err(failed(format!(
            "The SSH {name} rejected the new setting, so it was taken out again: {error}"
        )));
    }
    match effective_kex(host, side) {
        Ok(list) if !list.is_empty() && list.iter().all(|kex| is_post_quantum_kex(kex)) => {
            steps.push(format!(
                "Checked: the SSH {name} now {} only {}",
                side.verb(),
                list.join(", ")
            ));
        }
        Ok(_) => {
            put_back(host, path, previous.as_deref());
            return Err(failed(format!(
                "Another setting on this machine takes precedence, so the change had no effect and was taken out again. Look for KexAlgorithms in {}.",
                side.main_config()
            )));
        }
        Err(error) => {
            put_back(host, path, previous.as_deref());
            return Err(failed(format!(
                "The result could not be checked, so the change was taken out again: {error}"
            )));
        }
    }
    if let Err(error) = reload(host, side, &mut steps) {
        put_back(host, path, previous.as_deref());
        return Err(failed(format!("{error}. The change was taken out again.")));
    }
    Ok(outcome(
        true,
        format!(
            "The SSH {name} now {} only post-quantum hybrid key exchange.",
            side.verb()
        ),
        steps,
    ))
}

fn revert_kex(host: &dyn Host, side: Side) -> Result<Outcome, Error> {
    let failed = |message: String| Error::Failed(message);
    let path = side.drop_in();
    let name = side.name();
    let outcome = |changed: bool, message: String, steps: Vec<String>| Outcome {
        fix: side.id().into(),
        action: "revert".into(),
        changed,
        message,
        steps,
    };
    if !host.exists(path) {
        return Ok(outcome(
            false,
            "This fix is not in place. Nothing was changed.".to_string(),
            Vec::new(),
        ));
    }
    let Some(previous) = host.read(path).filter(|text| text.starts_with(MARKER)) else {
        return Err(failed(format!(
            "{path} was not written by Zernel. It was left alone."
        )));
    };

    let mut steps = Vec::new();
    std::fs::remove_file(host.at(path))
        .map_err(|error| failed(format!("{path} could not be removed: {error}")))?;
    steps.push(format!("Removed {path}"));

    if let Some(error) = config_error(host, side) {
        put_back(host, path, Some(&previous));
        return Err(failed(format!(
            "Without the file the SSH {name}'s configuration is not valid, so the file was put back: {error}"
        )));
    }
    if let Err(error) = reload(host, side, &mut steps) {
        put_back(host, path, Some(&previous));
        return Err(failed(format!("{error}. The file was put back.")));
    }
    if let Ok(list) = effective_kex(host, side) {
        steps.push(format!(
            "The SSH {name} now {}: {}",
            side.verb(),
            list.join(", ")
        ));
    }
    Ok(outcome(
        true,
        format!("The SSH {name} has the key exchange settings it had before the fix."),
        steps,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Status;
    use crate::system::{failed, ok, FakeHost};

    const DEFAULT: &str = "mlkem768x25519-sha256,sntrup761x25519-sha512,sntrup761x25519-sha512@openssh.com,curve25519-sha256,ecdh-sha2-nistp256";
    const HYBRIDS: &str =
        "mlkem768x25519-sha256,sntrup761x25519-sha512,sntrup761x25519-sha512@openssh.com";

    /// What OpenSSH would use: the KexAlgorithms line of our file if it is
    /// there, or the built-in list.
    fn kex(host: &FakeHost, path: &str) -> String {
        host.read(path)
            .and_then(|text| {
                text.lines().find_map(|line| {
                    line.trim()
                        .strip_prefix("KexAlgorithms ")
                        .map(str::to_string)
                })
            })
            .unwrap_or_else(|| DEFAULT.to_string())
    }

    /// A machine whose OpenSSH reads the two folders the fixes write to.
    fn machine() -> (tempfile::TempDir, FakeHost) {
        let dir = tempfile::tempdir().unwrap();
        let host = FakeHost::new(dir.path());
        host.write("/usr/sbin/sshd", "");
        host.write("/usr/bin/ssh", "");
        host.write("/etc/ssh/sshd_config.d/.keep", "");
        host.write("/etc/ssh/ssh_config.d/.keep", "");
        host.write("/run/systemd/system/.keep", "");
        host.program("sshd", |host, args| match args {
            ["-t"] => ok(""),
            ["-T"] => ok(&format!(
                "port 22\nkexalgorithms {}\n",
                kex(host, SERVER_DROP_IN)
            )),
            _ => failed("unexpected"),
        });
        host.program("ssh", |host, _| {
            ok(&format!(
                "host localhost\nkexalgorithms {}\n",
                kex(host, CLIENT_DROP_IN)
            ))
        });
        host.program("systemctl", |_, _| ok(""));
        (dir, host)
    }

    fn server_status(host: &FakeHost) -> (Status, bool) {
        let finding = ssh::server_kex(host, &ssh::sshd_settings(host)).unwrap();
        (finding.status, finding.fix_applied)
    }

    #[test]
    fn the_server_fix_applies_and_reverts() {
        let (_dir, host) = machine();
        assert_eq!(server_status(&host), (Status::Vulnerable, false));

        let outcome = apply(&host, SERVER_KEX_FIX).unwrap();
        assert!(outcome.changed, "{outcome:?}");
        let written = host.read(SERVER_DROP_IN).unwrap();
        assert!(written.starts_with(MARKER));
        assert!(written.contains(&format!("\nKexAlgorithms {HYBRIDS}\n")));
        assert!(host.ran("sshd -t") && host.ran("systemctl reload ssh.service"));
        assert_eq!(server_status(&host), (Status::Hybrid, true));
        assert!(
            catalog(&host)
                .iter()
                .find(|fix| fix.id == SERVER_KEX_FIX)
                .unwrap()
                .applied
        );
        // Nothing is left behind beside the file.
        let left: Vec<_> = std::fs::read_dir(host.at("/etc/ssh/sshd_config.d"))
            .unwrap()
            .flatten()
            .map(|e| e.file_name())
            .collect();
        assert_eq!(left.len(), 2, "{left:?}");

        let outcome = revert(&host, SERVER_KEX_FIX).unwrap();
        assert!(outcome.changed);
        assert!(!host.exists(SERVER_DROP_IN));
        assert_eq!(server_status(&host), (Status::Vulnerable, false));
        assert_eq!(
            host.log
                .lock()
                .unwrap()
                .iter()
                .filter(|c| *c == "systemctl reload ssh.service")
                .count(),
            2
        );
        assert!(outcome.steps.last().unwrap().contains("curve25519-sha256"));
    }

    #[test]
    fn applying_or_reverting_twice_changes_nothing_the_second_time() {
        let (_dir, host) = machine();
        apply(&host, SERVER_KEX_FIX).unwrap();
        let again = apply(&host, SERVER_KEX_FIX).unwrap();
        assert!(!again.changed && again.message.contains("already in place"));
        revert(&host, SERVER_KEX_FIX).unwrap();
        let again = revert(&host, SERVER_KEX_FIX).unwrap();
        assert!(!again.changed && again.message.contains("not in place"));
    }

    #[test]
    fn a_file_somebody_else_wrote_is_left_alone() {
        let (_dir, host) = machine();
        let theirs = "# site policy\nKexAlgorithms curve25519-sha256\n";
        host.write(SERVER_DROP_IN, theirs);
        assert!(
            matches!(apply(&host, SERVER_KEX_FIX), Err(Error::Failed(m)) if m.contains("not written by Zernel"))
        );
        assert!(
            matches!(revert(&host, SERVER_KEX_FIX), Err(Error::Failed(m)) if m.contains("not written by Zernel"))
        );
        assert_eq!(host.read(SERVER_DROP_IN).unwrap(), theirs);
        assert!(!catalog(&host)[0].applied);
    }

    #[test]
    fn a_rejected_setting_is_taken_out_again() {
        let (_dir, host) = machine();
        host.program("sshd", |host, args| match args {
            ["-t"] if host.exists(SERVER_DROP_IN) => failed("Bad SSH2 KexAlgorithms"),
            ["-t"] => ok(""),
            _ => ok(&format!("kexalgorithms {}\n", kex(host, SERVER_DROP_IN))),
        });
        let error = apply(&host, SERVER_KEX_FIX).unwrap_err();
        assert!(
            matches!(&error, Error::Failed(m) if m.contains("Bad SSH2 KexAlgorithms")),
            "{error}"
        );
        assert!(!host.exists(SERVER_DROP_IN));
        assert!(!host.ran("systemctl reload ssh.service"));
    }

    #[test]
    fn a_change_without_effect_is_taken_out_again() {
        let (_dir, host) = machine();
        // sshd_config sets its own list before it reads the folder.
        host.program("sshd", |_, args| match args {
            ["-t"] => ok(""),
            _ => ok(&format!("kexalgorithms {DEFAULT}\n")),
        });
        let error = apply(&host, SERVER_KEX_FIX).unwrap_err();
        assert!(
            matches!(&error, Error::Failed(m) if m.contains("takes precedence") && m.contains("/etc/ssh/sshd_config"))
        );
        assert!(!host.exists(SERVER_DROP_IN));
        assert!(!host.ran("systemctl reload ssh.service"));
    }

    #[test]
    fn a_failed_reload_is_undone_both_ways() {
        let (_dir, host) = machine();
        host.program("systemctl", |_, args| match args {
            ["reload", ..] => failed("Job for ssh.service failed"),
            _ => ok(""),
        });
        let error = apply(&host, SERVER_KEX_FIX).unwrap_err();
        assert!(
            matches!(&error, Error::Failed(m) if m.contains("could not be reloaded") && m.contains("taken out again"))
        );
        assert!(!host.exists(SERVER_DROP_IN));

        host.program("systemctl", |_, _| ok(""));
        apply(&host, SERVER_KEX_FIX).unwrap();
        let written = host.read(SERVER_DROP_IN).unwrap();
        host.program("systemctl", |_, args| match args {
            ["reload", ..] => failed("Job for ssh.service failed"),
            _ => ok(""),
        });
        assert!(
            matches!(revert(&host, SERVER_KEX_FIX), Err(Error::Failed(m)) if m.contains("put back"))
        );
        assert_eq!(host.read(SERVER_DROP_IN).unwrap(), written);
    }

    #[test]
    fn a_stopped_server_is_not_started() {
        let (_dir, host) = machine();
        host.program("systemctl", |_, args| match args {
            ["is-active", ..] => failed(""),
            _ => ok(""),
        });
        let outcome = apply(&host, SERVER_KEX_FIX).unwrap();
        assert!(
            outcome.changed
                && outcome
                    .steps
                    .iter()
                    .any(|step| step.contains("is not running"))
        );
        assert!(!host.ran("systemctl reload ssh.service"));
    }

    #[test]
    fn kerberos_key_exchange_is_not_switched_off_for_anyone() {
        let (_dir, host) = machine();
        host.program("sshd", |_, _| {
            ok(&format!(
                "gssapikeyexchange yes\ngssapikexalgorithms gss-curve25519-sha256-,gss-group14-sha256-\nkexalgorithms {DEFAULT}\n"
            ))
        });
        let error = apply(&host, SERVER_KEX_FIX).unwrap_err();
        assert!(
            matches!(&error, Error::Failed(m) if m.contains("GSSAPIKeyExchange")),
            "{error}"
        );
        assert!(!host.exists(SERVER_DROP_IN));
        let finding = ssh::server_kex(&host, &ssh::sshd_settings(&host)).unwrap();
        assert_eq!(finding.status, Status::Vulnerable);
        assert!(finding
            .evidence
            .iter()
            .any(|line| line.contains("gss-curve25519-sha256-")));
    }

    #[test]
    fn an_openssh_without_hybrids_is_not_touched() {
        let (_dir, host) = machine();
        host.program("sshd", |_, _| {
            ok("kexalgorithms curve25519-sha256,diffie-hellman-group14-sha256\n")
        });
        assert!(
            matches!(apply(&host, SERVER_KEX_FIX), Err(Error::Failed(m)) if m.contains("Upgrade"))
        );
        assert!(!host.exists(SERVER_DROP_IN));
    }

    #[test]
    fn a_server_someone_already_limited_is_left_as_it_is() {
        let (_dir, host) = machine();
        host.program("sshd", |_, _| ok(&format!("kexalgorithms {HYBRIDS}\n")));
        let outcome = apply(&host, SERVER_KEX_FIX).unwrap();
        assert!(!outcome.changed && outcome.message.contains("already accepts only"));
        assert!(!host.exists(SERVER_DROP_IN));
    }

    #[test]
    fn the_client_fix_applies_and_reverts_without_touching_services() {
        let (_dir, host) = machine();
        let outcome = apply(&host, CLIENT_KEX_FIX).unwrap();
        assert!(outcome.changed);
        let written = host.read(CLIENT_DROP_IN).unwrap();
        assert!(
            written.starts_with(MARKER)
                && written.contains(&format!("Host *\n    KexAlgorithms {HYBRIDS}\n"))
        );
        let finding = ssh::client_kex(&host).unwrap();
        assert_eq!(
            (finding.status, finding.fix_applied),
            (Status::Hybrid, true)
        );
        assert!(!host.exists(SERVER_DROP_IN));

        assert!(revert(&host, CLIENT_KEX_FIX).unwrap().changed);
        assert!(!host.exists(CLIENT_DROP_IN));
        assert_eq!(ssh::client_kex(&host).unwrap().status, Status::Vulnerable);
        assert!(host
            .log
            .lock()
            .unwrap()
            .iter()
            .all(|command| !command.starts_with("systemctl")));
    }

    #[test]
    fn unknown_and_user_fixes_are_refused() {
        let (_dir, host) = machine();
        assert!(matches!(apply(&host, "rm -rf"), Err(Error::Unknown(id)) if id == "rm -rf"));
        assert!(matches!(check("rm -rf"), Err(Error::Unknown(_))));
        assert!(matches!(check(SIGN_MODELS_FIX), Err(Error::UserScope(_))));
        assert!(check(SERVER_KEX_FIX).is_ok() && check(CLIENT_KEX_FIX).is_ok());
        assert!(
            matches!(apply(&host, SIGN_MODELS_FIX), Err(Error::UserScope(m)) if m.contains("zernel pqc sign-models"))
        );
        assert!(matches!(
            revert(&host, SIGN_MODELS_FIX),
            Err(Error::UserScope(_))
        ));
        assert!(host.log.lock().unwrap().is_empty());
    }

    #[test]
    fn odd_names_never_reach_a_configuration_file() {
        assert!(is_plain_name("sntrup761x25519-sha512@openssh.com"));
        assert!(!is_plain_name("mlkem768x25519-sha256\nPermitRootLogin yes"));
        assert!(!is_plain_name("mlkem768 x"));
        assert!(!is_plain_name(""));
        let (_dir, host) = machine();
        host.program("sshd", |_, _| {
            ok("kexalgorithms mlkem768x25519-sha256;x,curve25519-sha256\n")
        });
        assert!(
            matches!(apply(&host, SERVER_KEX_FIX), Err(Error::Failed(m)) if m.contains("safely"))
        );
        assert!(!host.exists(SERVER_DROP_IN));
    }

    #[test]
    fn every_fix_says_what_it_changes_and_how_to_undo_it() {
        let (_dir, host) = machine();
        let fixes = catalog(&host);
        assert_eq!(fixes.len(), 3);
        for fix in &fixes {
            assert!(!fix.changes.is_empty() && !fix.risk.is_empty() && !fix.description.is_empty());
            assert!(
                fix.apply_command.contains(&fix.id) && fix.revert_command.contains("zernel pqc")
            );
            // House style: no em dashes in anything a user reads.
            let text = serde_json::to_string(fix).unwrap();
            assert!(!text.contains('\u{2014}'), "{text}");
        }
        assert_eq!(
            fixes
                .iter()
                .filter(|fix| fix.scope == Scope::System)
                .count(),
            2
        );
    }
}
