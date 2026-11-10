// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! The scan: look at this machine's cryptography and say where it stands.
//!
//! Every check reads real state: effective SSH settings, key and
//! certificate files, configuration files. A check that finds nothing to
//! look at reports nothing. None of them changes anything.

pub mod certs;
pub mod other;
pub mod ssh;
pub mod tls;

use crate::model::{counts, printable, score, Report, REPORT_VERSION};
use crate::system::Host;

/// The version of the TLS library this program runs with, which is the
/// system's.
pub fn library_version() -> (i64, String) {
    (
        openssl::version::number(),
        openssl::version::version().to_string(),
    )
}

pub fn run(host: &dyn Host) -> Report {
    let (number, text) = library_version();
    run_with(host, number, &text, chrono::Utc::now())
}

/// The scan with the things a test wants to choose.
pub fn run_with(
    host: &dyn Host,
    tls_number: i64,
    tls_text: &str,
    now: chrono::DateTime<chrono::Utc>,
) -> Report {
    let mut findings = Vec::new();
    let mut assets = Vec::new();

    // Most urgent first: what protects the secrecy of traffic.
    let sshd = ssh::sshd_settings(host);
    findings.extend(ssh::server_kex(host, &sshd));
    findings.extend(ssh::client_kex(host));
    findings.push(tls::library(host, tls_number, tls_text));
    findings.extend(tls::nginx(host, tls_number));
    findings.extend(other::wireguard(host));

    // Integrity of what is stored.
    findings.extend(other::models(host));
    findings.extend(other::packages(host));

    // Identity.
    let (finding, found) = ssh::host_keys(host, &sshd);
    findings.extend(finding);
    assets.extend(found);
    let (finding, found) = ssh::user_keys(host);
    findings.extend(finding);
    assets.extend(found);
    let (finding, found) = certs::certificates(host, now);
    findings.extend(finding);
    assets.extend(found);

    // File names, account names and the names in certificates come from
    // the machine, not from us.
    for finding in &mut findings {
        for line in &mut finding.evidence {
            *line = printable(line);
        }
    }
    for asset in &mut assets {
        asset.location = printable(&asset.location);
        asset.owner = asset.owner.as_deref().map(printable);
    }

    Report {
        version: REPORT_VERSION,
        scanned_at: now.to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
        hostname: host
            .read("/etc/hostname")
            .map(|name| name.trim().to_string())
            .unwrap_or_default(),
        score: score(&findings),
        counts: counts(&findings, &assets, now),
        findings,
        assets,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Status;
    use crate::sshkey;
    use crate::system::FakeHost;

    /// A machine like a freshly installed Zernel.
    pub fn fresh() -> (tempfile::TempDir, FakeHost) {
        let dir = tempfile::tempdir().unwrap();
        let host = FakeHost::new(dir.path());
        host.write("/etc/hostname", "zernel\n");
        host.write(
            "/etc/passwd",
            "root:x:0:0:root:/root:/bin/bash\nzernel:x:1000:1000::/home/zernel:/bin/bash\n",
        );
        host.write("/usr/sbin/sshd", "");
        host.write("/usr/bin/ssh", "");
        host.write("/etc/ssh/ssh_host_rsa_key.pub", &sshkey::rsa_line(3072));
        host.write("/etc/ssh/ssh_host_ed25519_key.pub", ssh::ED25519_LINE);
        host.write("/etc/ssl/openssl.cnf", "openssl_conf = openssl_init\n");
        host.write(
            "/etc/apt/trusted.gpg.d/debian-archive-trixie-automatic.asc",
            "",
        );
        host.answers("sshd", &["-T"], ssh::DEFAULT_SSHD);
        host.answers(
            "ssh",
            &["-G", "localhost"],
            "kexalgorithms mlkem768x25519-sha256,sntrup761x25519-sha512,curve25519-sha256,ecdh-sha2-nistp256\n",
        );
        (dir, host)
    }

    #[test]
    fn a_fresh_machine_reports_what_is_really_there() {
        let (_dir, host) = fresh();
        let now = chrono::Utc::now();
        let report = run_with(&host, 0x3050_0070, "OpenSSL 3.5.7 9 Jun 2026", now);
        let ids: Vec<&str> = report.findings.iter().map(|f| f.id.as_str()).collect();
        assert_eq!(
            ids,
            [
                "ssh.server.kex",
                "ssh.client.kex",
                "tls.library",
                "packages.signatures",
                "ssh.host-keys"
            ]
        );
        let status = |id: &str| report.findings.iter().find(|f| f.id == id).unwrap().status;
        assert_eq!(status("ssh.server.kex"), Status::Vulnerable);
        assert_eq!(status("ssh.client.kex"), Status::Vulnerable);
        assert_eq!(status("tls.library"), Status::Hybrid);
        assert_eq!(status("ssh.host-keys"), Status::Vulnerable);

        // 3 of 3 + 3 + 3 + 2 + 1 points: only the TLS library is protected.
        assert_eq!(
            (
                report.score.earned,
                report.score.possible,
                report.score.waiting
            ),
            (3, 12, 3)
        );
        assert_eq!(report.score.value, 25);
        assert_eq!(
            (
                report.counts.fixable,
                report.counts.keys,
                report.counts.keys_vulnerable
            ),
            (2, 2, 2)
        );
        assert_eq!(report.hostname, "zernel");

        // The report is what goes over the wire.
        let json = serde_json::to_string(&report).unwrap();
        let back: Report = serde_json::from_str(&json).unwrap();
        assert_eq!(back.score, report.score);
        assert!(
            json.contains("\"status\":\"vulnerable\"")
                && json.contains("\"exposure\":\"confidentiality\"")
        );
    }

    #[test]
    fn the_scan_changes_nothing() {
        let (dir, host) = fresh();
        let before = snapshot(dir.path());
        run_with(&host, 0x3050_0070, "OpenSSL 3.5.7", chrono::Utc::now());
        assert_eq!(snapshot(dir.path()), before);
        assert!(host
            .log
            .lock()
            .unwrap()
            .iter()
            .all(|c| c == "sshd -T" || c == "ssh -G localhost"));
    }

    fn snapshot(root: &std::path::Path) -> Vec<(std::path::PathBuf, Vec<u8>)> {
        let mut out = Vec::new();
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(dir).unwrap().flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else {
                    out.push((path.clone(), std::fs::read(&path).unwrap()));
                }
            }
        }
        out.sort();
        out
    }
}
