// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! SSH: how keys are agreed (the part a recording of today's traffic
//! depends on), and which keys identify hosts and users.

use crate::model::{key_status, Asset, Exposure, Finding, Status};
use crate::sshkey;
use crate::system::{accounts, Host};

pub const SERVER_KEX_FIX: &str = "ssh-server-pq-kex";
pub const CLIENT_KEX_FIX: &str = "ssh-client-pq-kex";
pub const SERVER_DROP_IN: &str = "/etc/ssh/sshd_config.d/00-zernel-pqc.conf";
pub const CLIENT_DROP_IN: &str = "/etc/ssh/ssh_config.d/00-zernel-pqc.conf";
/// First line of every file a fix writes. A file without it is not ours.
pub const MARKER: &str = "# Written by zernel-pqcd";

/// OpenSSH's post-quantum key exchanges are all hybrids: ML-KEM or
/// Streamlined NTRU Prime together with an elliptic curve.
pub fn is_post_quantum_kex(name: &str) -> bool {
    name.starts_with("mlkem") || name.starts_with("sntrup")
}

/// The value of `keyword` in the output of `sshd -T` or `ssh -G`, which
/// print one lower-case keyword and its value per line.
pub fn setting(output: &str, keyword: &str) -> Option<Vec<String>> {
    output.lines().find_map(|line| {
        let (key, value) = line.trim().split_once(char::is_whitespace)?;
        (key == keyword).then(|| {
            value
                .split(',')
                .map(|item| item.trim().to_string())
                .collect()
        })
    })
}

/// Whether a fix's file is in place.
pub fn drop_in_present(host: &dyn Host, path: &str) -> bool {
    host.read(path).is_some_and(|text| text.starts_with(MARKER))
}

/// Whether key exchange through Kerberos is switched on in the output of
/// `sshd -T` or `ssh -G`. Debian's OpenSSH has it, off unless
/// `GSSAPIKeyExchange yes` is set. It has no post-quantum form.
pub fn gssapi_kex_on(output: &str) -> bool {
    setting(output, "gssapikeyexchange").is_some_and(|value| value == ["yes"])
}

/// Every key exchange in effect, from the output of `sshd -T` or
/// `ssh -G`: the `KexAlgorithms` list, and the Kerberos ones where those
/// are switched on.
pub fn kex_in_effect(output: &str) -> Option<Vec<String>> {
    let mut list = setting(output, "kexalgorithms")?;
    if gssapi_kex_on(output) {
        let kerberos = setting(output, "gssapikexalgorithms").unwrap_or_default();
        list.extend(kerberos.into_iter().filter(|name| !name.is_empty()));
    }
    Some(list)
}

/// The words for one side of a connection.
struct Side {
    id: &'static str,
    title: &'static str,
    name: &'static str,
    /// "accepts" for the server, "offers" for the client.
    verb: &'static str,
    /// "accepted" or "offered".
    done: &'static str,
    /// Who is at the other end.
    peer: &'static str,
    advice: &'static str,
    fix: &'static str,
}

const SERVER: Side = Side {
    id: "ssh.server.kex",
    title: "SSH server: key exchange",
    name: "server",
    verb: "accepts",
    done: "accepted",
    peer: "client",
    advice: "Accept only post-quantum hybrid key exchange.",
    fix: SERVER_KEX_FIX,
};

const CLIENT: Side = Side {
    id: "ssh.client.kex",
    title: "SSH client: key exchange",
    name: "client",
    verb: "offers",
    done: "offered",
    peer: "server",
    advice: "Offer only post-quantum hybrid key exchange.",
    fix: CLIENT_KEX_FIX,
};

fn kex_finding(side: &Side, fix_applied: bool, settings: Result<String, String>) -> Finding {
    let name = side.name;
    let mut finding = Finding {
        id: side.id.into(),
        area: "SSH".into(),
        title: side.title.into(),
        status: Status::Unknown,
        exposure: Exposure::Confidentiality,
        summary: String::new(),
        evidence: Vec::new(),
        advice: String::new(),
        fix: Some(side.fix.into()),
        fix_applied,
        waiting_on: None,
    };
    let read = settings.and_then(|output| {
        let list = kex_in_effect(&output)
            .ok_or_else(|| "no kexalgorithms line was printed".to_string())?;
        Ok((list, gssapi_kex_on(&output)))
    });
    let (list, kerberos) = match read {
        Ok(read) => read,
        Err(reason) => {
            finding.summary = format!("The SSH {name}'s key exchange settings could not be read.");
            finding.evidence.push(reason);
            finding.fix = None;
            return finding;
        }
    };
    let (hybrid, classical): (Vec<String>, Vec<String>) =
        list.into_iter().partition(|kex| is_post_quantum_kex(kex));
    if !hybrid.is_empty() {
        finding.evidence.push(format!(
            "Post-quantum hybrid, {}: {}",
            side.done,
            hybrid.join(", ")
        ));
    }
    if !classical.is_empty() {
        finding.evidence.push(format!(
            "Classical only, {}: {}",
            side.done,
            classical.join(", ")
        ));
    }
    if kerberos {
        finding
            .evidence
            .push("Key exchange through Kerberos is switched on (GSSAPIKeyExchange yes)".into());
    }
    if classical.is_empty() && !hybrid.is_empty() {
        finding.status = Status::Hybrid;
        finding.summary =
            format!("The SSH {name} only agrees keys with a post-quantum hybrid key exchange.");
        finding.advice = "Nothing to do.".into();
    } else if hybrid.is_empty() {
        finding.status = Status::Vulnerable;
        finding.summary = format!("The SSH {name} has no post-quantum key exchange at all.");
        finding.advice = "Upgrade OpenSSH to 9.0 or later.".into();
        finding.fix = None;
    } else {
        finding.status = Status::Vulnerable;
        finding.summary = format!(
            "The SSH {name} prefers a post-quantum hybrid key exchange but still {} classical ones, so a session with an older {} can be recorded now and decrypted later.",
            side.verb, side.peer
        );
        finding.advice = side.advice.into();
    }
    finding
}

/// The server side. None when no SSH server is installed.
pub fn server_kex(host: &dyn Host, sshd_settings: &Result<String, String>) -> Option<Finding> {
    if !host.exists("/usr/sbin/sshd") {
        return None;
    }
    Some(kex_finding(
        &SERVER,
        drop_in_present(host, SERVER_DROP_IN),
        sshd_settings.clone(),
    ))
}

/// The client side: what `ssh` on this machine offers by default.
pub fn client_kex(host: &dyn Host) -> Option<Finding> {
    if !host.exists("/usr/bin/ssh") {
        return None;
    }
    Some(kex_finding(
        &CLIENT,
        drop_in_present(host, CLIENT_DROP_IN),
        ssh_settings(host),
    ))
}

/// What `ssh -G` prints: the settings the client uses for a host that no
/// configuration names.
pub fn ssh_settings(host: &dyn Host) -> Result<String, String> {
    match host.run("ssh", &["-G", "localhost"]) {
        Some(output) if output.ok => Ok(output.stdout),
        Some(output) => Err(format!("ssh -G failed: {}", output.stderr.trim())),
        None => Err("ssh could not be started".to_string()),
    }
}

/// What `sshd -T` prints: the settings the server really runs with.
pub fn sshd_settings(host: &dyn Host) -> Result<String, String> {
    match host.run("sshd", &["-T"]) {
        Some(output) if output.ok => Ok(output.stdout),
        Some(output) => Err(format!("sshd -T failed: {}", output.stderr.trim())),
        None => Err("sshd could not be started".to_string()),
    }
}

fn key_asset(
    kind: &str,
    key: &sshkey::PublicKey,
    location: String,
    owner: Option<String>,
) -> Asset {
    Asset {
        kind: kind.into(),
        algorithm: key.algorithm.clone(),
        bits: key.bits,
        status: key_status(&key.algorithm, key.bits),
        location,
        owner,
        expires: None,
    }
}

fn describe(asset: &Asset) -> String {
    let size = asset
        .bits
        .map(|bits| format!("-{bits}"))
        .unwrap_or_default();
    match &asset.owner {
        Some(owner) => format!("{}{size}: {} ({owner})", asset.algorithm, asset.location),
        None => format!("{}{size}: {}", asset.algorithm, asset.location),
    }
}

/// The keys that identify this machine to SSH clients.
pub fn host_keys(
    host: &dyn Host,
    sshd_settings: &Result<String, String>,
) -> (Option<Finding>, Vec<Asset>) {
    let mut files: Vec<String> = match sshd_settings {
        Ok(output) => output
            .lines()
            .filter_map(|line| line.trim().strip_prefix("hostkey "))
            .map(|path| format!("{}.pub", path.trim()))
            .collect(),
        Err(_) => Vec::new(),
    };
    if files.is_empty() {
        if let Ok(entries) = std::fs::read_dir(host.at("/etc/ssh")) {
            files = entries
                .flatten()
                .map(|entry| host.shown(&entry.path()))
                .filter(|path| path.contains("ssh_host_") && path.ends_with("_key.pub"))
                .collect();
        }
    }
    files.sort();
    let assets: Vec<Asset> = files
        .iter()
        .filter_map(|path| {
            let key = host
                .read(path)
                .and_then(|text| text.lines().find_map(sshkey::parse_line))?;
            Some(key_asset("ssh-host-key", &key, path.clone(), None))
        })
        .collect();
    if assets.is_empty() {
        return (None, assets);
    }
    let worst = assets
        .iter()
        .map(|a| a.status)
        .min()
        .unwrap_or(Status::Unknown);
    let weak = worst == Status::Weak;
    let finding = Finding {
        id: "ssh.host-keys".into(),
        area: "SSH".into(),
        title: "SSH server: host keys".into(),
        status: worst,
        exposure: Exposure::Authentication,
        summary: if weak {
            "At least one host key is too weak to use today.".into()
        } else {
            "The keys that identify this machine to SSH clients use classical signatures.".into()
        },
        evidence: assets.iter().map(describe).collect(),
        advice: if weak {
            "Remove the weak host key and its HostKey line. Ed25519 is the best choice available."
                .into()
        } else {
            "Nothing can be done yet. Recorded sessions are not at risk from this: a host key only matters while a connection is being made.".into()
        },
        fix: None,
        fix_applied: false,
        waiting_on: (!weak).then(|| "OpenSSH has no post-quantum host key type yet.".to_string()),
    };
    (Some(finding), assets)
}

/// How much of a user's folder is looked at, and how much of what is
/// found is listed in a finding. The inventory lists everything found.
const MAX_FILES_PER_FOLDER: usize = 500;
const MAX_KEYS_PER_FILE: usize = 500;
const MAX_EVIDENCE: usize = 20;

/// The keys users log in with: their own, and the ones they accept.
pub fn user_keys(host: &dyn Host) -> (Option<Finding>, Vec<Asset>) {
    let mut assets = Vec::new();
    for (user, home) in accounts(host) {
        // These folders belong to users, and this may be running as root:
        // links are not followed, and no folder or file is read without
        // end.
        let dir = format!("{home}/.ssh");
        if !host.is_own_dir(&dir) {
            continue;
        }
        let Ok(entries) = std::fs::read_dir(host.at(&dir)) else {
            continue;
        };
        let mut names: Vec<String> = entries
            .flatten()
            .take(MAX_FILES_PER_FOLDER)
            .filter_map(|e| e.file_name().into_string().ok())
            .collect();
        names.sort();
        for name in names {
            let path = format!("{dir}/{name}");
            let kind = if name.ends_with(".pub") {
                "ssh-user-key"
            } else if name == "authorized_keys" || name == "authorized_keys2" {
                "ssh-authorized-key"
            } else {
                continue;
            };
            let Some(text) = host.read_owned(&path) else {
                continue;
            };
            let keys = text.lines().filter_map(sshkey::parse_line);
            for key in keys.take(MAX_KEYS_PER_FILE) {
                assets.push(key_asset(kind, &key, path.clone(), Some(user.clone())));
            }
        }
    }
    if assets.is_empty() {
        return (None, assets);
    }
    let mut evidence: Vec<String> = assets.iter().take(MAX_EVIDENCE).map(describe).collect();
    if assets.len() > MAX_EVIDENCE {
        evidence.push(format!("and {} more", assets.len() - MAX_EVIDENCE));
    }
    let worst = assets
        .iter()
        .map(|a| a.status)
        .min()
        .unwrap_or(Status::Unknown);
    let weak = worst == Status::Weak;
    let finding = Finding {
        id: "ssh.user-keys".into(),
        area: "SSH".into(),
        title: "SSH: user keys".into(),
        status: worst,
        exposure: Exposure::Authentication,
        summary: if weak {
            "At least one user key is too weak to use today.".into()
        } else {
            "The keys users log in with use classical signatures.".into()
        },
        evidence,
        advice: if weak {
            "Replace DSA keys and RSA keys shorter than 2048 bits now: ssh-keygen -t ed25519."
                .into()
        } else {
            "Nothing can be done yet. Recorded sessions are not at risk from this.".into()
        },
        fix: None,
        fix_applied: false,
        waiting_on: (!weak).then(|| "OpenSSH has no post-quantum user key type yet.".to_string()),
    };
    (Some(finding), assets)
}

/// What a fresh Debian 13 `sshd -T` prints for the lines used here.
#[cfg(test)]
pub const DEFAULT_SSHD: &str = "port 22\nkexalgorithms mlkem768x25519-sha256,sntrup761x25519-sha512,sntrup761x25519-sha512@openssh.com,curve25519-sha256,curve25519-sha256@libssh.org,ecdh-sha2-nistp256,ecdh-sha2-nistp384,ecdh-sha2-nistp521\nhostkey /etc/ssh/ssh_host_rsa_key\nhostkey /etc/ssh/ssh_host_ed25519_key\n";

#[cfg(test)]
pub const ED25519_LINE: &str =
    "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl root@zernel";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::FakeHost;

    fn machine() -> (tempfile::TempDir, FakeHost) {
        let dir = tempfile::tempdir().unwrap();
        let host = FakeHost::new(dir.path());
        host.write("/usr/sbin/sshd", "");
        host.write("/usr/bin/ssh", "");
        host.write("/etc/ssh/ssh_host_rsa_key.pub", &sshkey::rsa_line(3072));
        host.write("/etc/ssh/ssh_host_ed25519_key.pub", ED25519_LINE);
        host.answers("sshd", &["-T"], DEFAULT_SSHD);
        (dir, host)
    }

    #[test]
    fn settings_are_read_by_keyword() {
        assert_eq!(
            setting("a 1\nkexalgorithms x,y\n", "kexalgorithms").unwrap(),
            ["x", "y"]
        );
        assert!(setting("kexalgorithmsx y\n", "kexalgorithms").is_none());
    }

    #[test]
    fn the_default_server_is_vulnerable_and_fixable() {
        let (_dir, host) = machine();
        let finding = server_kex(&host, &sshd_settings(&host)).unwrap();
        assert_eq!(finding.status, Status::Vulnerable);
        assert_eq!(finding.fix.as_deref(), Some(SERVER_KEX_FIX));
        assert!(!finding.fix_applied);
        assert!(finding.evidence[0].contains("mlkem768x25519-sha256"));
        assert!(
            finding.evidence[1].contains("curve25519-sha256")
                && !finding.evidence[1].contains("mlkem")
        );
    }

    #[test]
    fn a_server_limited_to_hybrids_is_protected() {
        let (_dir, host) = machine();
        host.answers(
            "sshd",
            &["-T"],
            "kexalgorithms mlkem768x25519-sha256,sntrup761x25519-sha512\n",
        );
        host.write(
            SERVER_DROP_IN,
            &format!("{MARKER}\nKexAlgorithms mlkem768x25519-sha256\n"),
        );
        let finding = server_kex(&host, &sshd_settings(&host)).unwrap();
        assert_eq!(finding.status, Status::Hybrid);
        assert!(finding.fix_applied);
    }

    #[test]
    fn kerberos_key_exchange_counts_only_where_it_is_switched_on() {
        let off = "gssapikeyexchange no\ngssapikexalgorithms gss-group14-sha256-,gss-curve25519-sha256-\nkexalgorithms mlkem768x25519-sha256\n";
        assert_eq!(kex_in_effect(off).unwrap(), ["mlkem768x25519-sha256"]);
        let on = off.replace("gssapikeyexchange no", "gssapikeyexchange yes");
        assert_eq!(kex_in_effect(&on).unwrap().len(), 3);

        // A server limited to hybrids that still agrees keys through
        // Kerberos is not protected.
        let (_dir, host) = machine();
        host.answers("sshd", &["-T"], &on);
        let finding = server_kex(&host, &sshd_settings(&host)).unwrap();
        assert_eq!(finding.status, Status::Vulnerable);
        assert!(finding
            .evidence
            .iter()
            .any(|line| line.contains("GSSAPIKeyExchange yes")));
    }

    #[test]
    fn the_two_sides_are_worded_for_what_they_do() {
        let (_dir, host) = machine();
        host.answers(
            "ssh",
            &["-G", "localhost"],
            "kexalgorithms mlkem768x25519-sha256,curve25519-sha256\n",
        );
        let server = server_kex(&host, &sshd_settings(&host)).unwrap();
        let client = client_kex(&host).unwrap();
        assert!(
            server.summary.contains("still accepts") && server.summary.contains("older client")
        );
        assert!(client.summary.contains("still offers") && client.summary.contains("older server"));
        assert!(client.evidence[0].starts_with("Post-quantum hybrid, offered:"));
        assert!(client.advice.starts_with("Offer only"));
    }

    #[test]
    fn an_old_server_cannot_be_fixed_by_configuration() {
        let (_dir, host) = machine();
        host.answers(
            "sshd",
            &["-T"],
            "kexalgorithms curve25519-sha256,diffie-hellman-group14-sha256\n",
        );
        let finding = server_kex(&host, &sshd_settings(&host)).unwrap();
        assert_eq!(finding.status, Status::Vulnerable);
        assert!(finding.fix.is_none());
    }

    #[test]
    fn unreadable_settings_are_reported_as_such() {
        let (_dir, host) = machine();
        host.fails("sshd", &["-T"], "sshd: no hostkeys available");
        let finding = server_kex(&host, &sshd_settings(&host)).unwrap();
        assert_eq!(finding.status, Status::Unknown);
        assert!(finding.evidence[0].contains("no hostkeys"));
        assert!(finding.fix.is_none());
    }

    #[test]
    fn no_server_installed_is_no_finding() {
        let dir = tempfile::tempdir().unwrap();
        let host = FakeHost::new(dir.path());
        assert!(server_kex(&host, &sshd_settings(&host)).is_none());
        assert!(client_kex(&host).is_none());
    }

    #[test]
    fn the_client_is_judged_by_what_ssh_reports() {
        let (_dir, host) = machine();
        host.answers(
            "ssh",
            &["-G", "localhost"],
            "user root\nkexalgorithms mlkem768x25519-sha256,ecdh-sha2-nistp256\n",
        );
        let finding = client_kex(&host).unwrap();
        assert_eq!(
            (finding.status, finding.fix.as_deref()),
            (Status::Vulnerable, Some(CLIENT_KEX_FIX))
        );
    }

    #[test]
    fn host_keys_come_from_the_servers_own_list() {
        let (_dir, host) = machine();
        host.write(
            "/etc/ssh/ssh_host_ecdsa_key.pub",
            "ecdsa-sha2-nistp256 AAAA unused, not in sshd -T",
        );
        let (finding, assets) = host_keys(&host, &sshd_settings(&host));
        let finding = finding.unwrap();
        assert_eq!(assets.len(), 2);
        assert_eq!(finding.status, Status::Vulnerable);
        assert!(finding.waiting_on.is_some());
        assert!(finding
            .evidence
            .iter()
            .any(|line| line.starts_with("RSA-3072: /etc/ssh/ssh_host_rsa_key.pub")));
    }

    #[test]
    fn a_short_rsa_host_key_is_weak_and_not_waiting_on_anyone() {
        let (_dir, host) = machine();
        host.write("/etc/ssh/ssh_host_rsa_key.pub", &sshkey::rsa_line(1024));
        let (finding, _) = host_keys(&host, &sshd_settings(&host));
        let finding = finding.unwrap();
        assert_eq!(finding.status, Status::Weak);
        assert!(finding.waiting_on.is_none());
    }

    #[test]
    fn user_keys_are_found_per_account() {
        let (_dir, host) = machine();
        host.write(
            "/etc/passwd",
            "root:x:0:0:root:/root:/bin/bash\ndaemon:x:1:1:daemon:/usr/sbin:/usr/sbin/nologin\nada:x:1000:1000:Ada:/home/ada:/bin/bash\n",
        );
        host.write("/home/ada/.ssh/id_ed25519.pub", ED25519_LINE);
        host.write("/home/ada/.ssh/id_ed25519", "PRIVATE, never read");
        host.write(
            "/home/ada/.ssh/authorized_keys",
            &format!("# laptop\n{}\n{ED25519_LINE}\n", sshkey::rsa_line(4096)),
        );
        host.write("/usr/sbin/.ssh/id_rsa.pub", &sshkey::rsa_line(1024));
        let (finding, assets) = user_keys(&host);
        assert_eq!(assets.len(), 3);
        assert!(assets.iter().all(|a| a.owner.as_deref() == Some("ada")));
        assert_eq!(
            assets
                .iter()
                .filter(|a| a.kind == "ssh-authorized-key")
                .count(),
            2
        );
        assert_eq!(finding.unwrap().status, Status::Vulnerable);
    }

    /// The daemon reads as root. A user must not be able to point it at
    /// somebody else's files.
    #[cfg(unix)]
    #[test]
    fn links_in_a_users_folder_are_not_followed() {
        use std::os::unix::fs::symlink;
        let (_dir, host) = machine();
        host.write(
            "/etc/passwd",
            "root:x:0:0:root:/root:/bin/bash\nada:x:1000:1000:Ada:/home/ada:/bin/bash\nmal:x:1001:1001::/home/mal:/bin/bash\n",
        );
        host.write("/root/.ssh/authorized_keys", &sshkey::rsa_line(4096));
        host.write("/home/ada/.ssh/id_ed25519.pub", ED25519_LINE);
        // mal's whole folder is a link to root's.
        std::fs::create_dir_all(host.at("/home/mal")).unwrap();
        symlink(host.at("/root/.ssh"), host.at("/home/mal/.ssh")).unwrap();
        // ada has a link to root's file among her keys.
        symlink(
            host.at("/root/.ssh/authorized_keys"),
            host.at("/home/ada/.ssh/stolen.pub"),
        )
        .unwrap();

        let (_, assets) = user_keys(&host);
        let found: Vec<(&str, &str)> = assets
            .iter()
            .map(|a| (a.owner.as_deref().unwrap(), a.location.as_str()))
            .collect();
        assert_eq!(
            found,
            [
                ("root", "/root/.ssh/authorized_keys"),
                ("ada", "/home/ada/.ssh/id_ed25519.pub")
            ]
        );
    }

    #[test]
    fn a_long_list_of_keys_is_cut_short_in_the_finding_only() {
        let (_dir, host) = machine();
        host.write("/etc/passwd", "ada:x:1000:1000:Ada:/home/ada:/bin/bash\n");
        host.write(
            "/home/ada/.ssh/authorized_keys",
            &format!("{ED25519_LINE}\n").repeat(30),
        );
        let (finding, assets) = user_keys(&host);
        let finding = finding.unwrap();
        assert_eq!(assets.len(), 30);
        assert_eq!(finding.evidence.len(), 21);
        assert_eq!(finding.evidence[20], "and 10 more");
    }
}
