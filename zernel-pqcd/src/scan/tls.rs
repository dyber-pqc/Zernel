// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! TLS: whether connections agree their keys with a post-quantum hybrid.
//!
//! OpenSSL 3.5 offers X25519MLKEM768 first unless a configuration says
//! otherwise, so this looks at the library's version and at the places a
//! configuration can narrow the list of key agreement groups.

use crate::model::{Exposure, Finding, Status};
use crate::system::Host;

/// OpenSSL version numbers are 0xMNN00PP0: 3.5.0 is 0x30500000.
pub const OPENSSL_3_5: i64 = 0x3050_0000;

fn has_hybrid(groups: &str) -> bool {
    groups.to_ascii_uppercase().contains("MLKEM")
}

/// `Groups = ...` and `Curves = ...` lines of an OpenSSL configuration
/// file that are in effect (not commented out), with their line numbers.
pub fn group_settings(config: &str) -> Vec<(usize, String)> {
    config
        .lines()
        .enumerate()
        .filter_map(|(index, line)| {
            let line = line.split('#').next().unwrap_or("").trim();
            let (key, value) = line.split_once('=')?;
            let key = key.trim().to_ascii_lowercase();
            (key == "groups" || key == "curves").then(|| (index + 1, value.trim().to_string()))
        })
        .collect()
}

/// The system's TLS library and its configuration.
pub fn library(host: &dyn Host, version_number: i64, version_text: &str) -> Finding {
    let mut finding = Finding {
        id: "tls.library".into(),
        area: "TLS".into(),
        title: "TLS: key agreement of the system library".into(),
        status: Status::Unknown,
        exposure: Exposure::Confidentiality,
        summary: String::new(),
        evidence: vec![format!("Library: {version_text}")],
        advice: String::new(),
        fix: None,
        fix_applied: false,
        waiting_on: None,
    };
    if version_number < OPENSSL_3_5 {
        finding.status = Status::Vulnerable;
        finding.summary = "The system's TLS library has no post-quantum key agreement.".into();
        finding.advice = "Upgrade to OpenSSL 3.5 or later.".into();
        return finding;
    }
    let path = "/etc/ssl/openssl.cnf";
    let settings = host
        .read(path)
        .map(|text| group_settings(&text))
        .unwrap_or_default();
    let narrowed: Vec<&(usize, String)> = settings
        .iter()
        .filter(|(_, value)| !has_hybrid(value))
        .collect();
    if narrowed.is_empty() {
        finding.status = Status::Hybrid;
        finding.summary =
            "Programs that use the system's TLS library offer the hybrid X25519MLKEM768 key agreement first.".into();
        if settings.is_empty() {
            finding
                .evidence
                .push(format!("{path} does not limit the key agreement groups"));
        } else {
            for (line, value) in &settings {
                finding
                    .evidence
                    .push(format!("{path}:{line} allows {value}"));
            }
        }
        finding.advice = "Nothing to do. This covers programs that use the system library. Programs with their own TLS code, such as web browsers and Go or Java programs, are not checked here.".into();
    } else {
        finding.status = Status::Vulnerable;
        finding.summary =
            "The system's TLS configuration limits key agreement to classical groups.".into();
        for (line, value) in narrowed {
            finding
                .evidence
                .push(format!("{path}:{line} allows only {value}"));
        }
        finding.advice = "Remove that setting, or put X25519MLKEM768 first in it.".into();
    }
    finding
}

fn nginx_files(host: &dyn Host) -> Vec<String> {
    let mut files = vec!["/etc/nginx/nginx.conf".to_string()];
    for dir in ["/etc/nginx/conf.d", "/etc/nginx/sites-enabled"] {
        if let Ok(entries) = std::fs::read_dir(host.at(dir)) {
            let mut names: Vec<String> = entries
                .flatten()
                .filter_map(|e| e.file_name().into_string().ok())
                .collect();
            names.sort();
            files.extend(names.into_iter().map(|name| format!("{dir}/{name}")));
        }
    }
    files
}

/// nginx, when it serves TLS. None when it is not installed or has no
/// certificate configured.
pub fn nginx(host: &dyn Host, version_number: i64) -> Option<Finding> {
    if !host.exists("/etc/nginx/nginx.conf") {
        return None;
    }
    let mut serves_tls = false;
    let mut curves = Vec::new();
    for file in nginx_files(host) {
        let Some(text) = host.read(&file) else {
            continue;
        };
        for (index, line) in text.lines().enumerate() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.starts_with("ssl_certificate ") {
                serves_tls = true;
            }
            if let Some(value) = line.strip_prefix("ssl_ecdh_curve ") {
                curves.push((
                    format!("{file}:{}", index + 1),
                    value.trim_end_matches(';').trim().to_string(),
                ));
            }
        }
    }
    if !serves_tls {
        return None;
    }
    let narrowed: Vec<&(String, String)> = curves
        .iter()
        .filter(|(_, value)| value != "auto" && !has_hybrid(value))
        .collect();
    let mut finding = Finding {
        id: "tls.nginx".into(),
        area: "TLS".into(),
        title: "TLS: nginx".into(),
        status: Status::Hybrid,
        exposure: Exposure::Confidentiality,
        summary: "nginx accepts the hybrid X25519MLKEM768 key agreement.".into(),
        evidence: Vec::new(),
        advice:
            "Nothing to do. Clients that do not offer a hybrid still get a classical key agreement."
                .into(),
        fix: None,
        fix_applied: false,
        waiting_on: None,
    };
    if version_number < OPENSSL_3_5 {
        finding.status = Status::Vulnerable;
        finding.summary =
            "nginx serves TLS with a library that has no post-quantum key agreement.".into();
        finding.advice = "Upgrade to OpenSSL 3.5 or later.".into();
    } else if !narrowed.is_empty() {
        finding.status = Status::Vulnerable;
        finding.summary = "nginx limits TLS key agreement to classical groups.".into();
        for (place, value) in narrowed {
            finding
                .evidence
                .push(format!("{place}: ssl_ecdh_curve {value}"));
        }
        finding.advice =
            "Remove ssl_ecdh_curve, or set it to X25519MLKEM768:X25519:prime256v1.".into();
    } else if curves.is_empty() {
        finding
            .evidence
            .push("No ssl_ecdh_curve setting: nginx uses the library's default groups".into());
    } else {
        for (place, value) in &curves {
            finding
                .evidence
                .push(format!("{place}: ssl_ecdh_curve {value}"));
        }
    }
    Some(finding)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::FakeHost;

    const TEXT: &str = "OpenSSL 3.5.7 9 Jun 2026";

    #[test]
    fn group_settings_ignore_comments() {
        let config = "# Groups = x\n[system_default_sect]\nGroups = X25519:secp256r1 # classical\n curves=P-256\nOther = 1\n";
        assert_eq!(
            group_settings(config),
            [
                (3, "X25519:secp256r1".to_string()),
                (4, "P-256".to_string())
            ]
        );
    }

    #[test]
    fn a_default_3_5_library_is_hybrid() {
        let dir = tempfile::tempdir().unwrap();
        let host = FakeHost::new(dir.path());
        host.write(
            "/etc/ssl/openssl.cnf",
            "openssl_conf = openssl_init\n#.include filename\n",
        );
        let finding = library(&host, 0x3050_0070, TEXT);
        assert_eq!(finding.status, Status::Hybrid);
        assert!(finding.evidence[1].contains("does not limit"));
    }

    #[test]
    fn an_old_library_and_a_narrowed_one_are_vulnerable() {
        let dir = tempfile::tempdir().unwrap();
        let host = FakeHost::new(dir.path());
        assert_eq!(
            library(&host, 0x3000_00d0, "OpenSSL 3.0.13").status,
            Status::Vulnerable
        );

        host.write(
            "/etc/ssl/openssl.cnf",
            "[system_default_sect]\nGroups = X25519:secp256r1\n",
        );
        let finding = library(&host, 0x3050_0070, TEXT);
        assert_eq!(finding.status, Status::Vulnerable);
        assert!(finding.evidence[1].contains("openssl.cnf:2 allows only X25519:secp256r1"));

        host.write("/etc/ssl/openssl.cnf", "Groups = X25519MLKEM768:X25519\n");
        assert_eq!(library(&host, 0x3050_0070, TEXT).status, Status::Hybrid);
    }

    #[test]
    fn nginx_is_only_reported_when_it_serves_tls() {
        let dir = tempfile::tempdir().unwrap();
        let host = FakeHost::new(dir.path());
        assert!(nginx(&host, 0x3050_0070).is_none());
        host.write(
            "/etc/nginx/nginx.conf",
            "http {\n  ssl_protocols TLSv1.2 TLSv1.3;\n}\n",
        );
        assert!(nginx(&host, 0x3050_0070).is_none());

        host.write(
            "/etc/nginx/sites-enabled/api",
            "server {\n  listen 443 ssl;\n  ssl_certificate /etc/ssl/api.pem;\n}\n",
        );
        let finding = nginx(&host, 0x3050_0070).unwrap();
        assert_eq!(finding.status, Status::Hybrid);

        host.write(
            "/etc/nginx/conf.d/tls.conf",
            "ssl_ecdh_curve X25519:prime256v1;\n",
        );
        let finding = nginx(&host, 0x3050_0070).unwrap();
        assert_eq!(finding.status, Status::Vulnerable);
        assert_eq!(
            finding.evidence,
            ["/etc/nginx/conf.d/tls.conf:1: ssl_ecdh_curve X25519:prime256v1"]
        );

        host.write(
            "/etc/nginx/conf.d/tls.conf",
            "# ssl_ecdh_curve X25519;\nssl_ecdh_curve X25519MLKEM768:X25519;\n",
        );
        assert_eq!(nginx(&host, 0x3050_0070).unwrap().status, Status::Hybrid);
        assert_eq!(
            nginx(&host, 0x3000_00d0).unwrap().status,
            Status::Vulnerable
        );
    }
}
