// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! Certificates of this machine and its services: which keys they hold
//! and when they run out.
//!
//! The list of public certificate authorities that every system carries
//! is left out: those are other people's keys, and nothing here can
//! change them.

use crate::model::{key_status, Asset, Exposure, Finding, Status};
use crate::system::Host;
use openssl::asn1::Asn1Time;
use openssl::pkey::{Id, KeyType};
use openssl::x509::X509;
use std::path::{Path, PathBuf};

const MAX_FILE: u64 = 1 << 20;
const MAX_FILES: usize = 2000;

fn looks_like_certificate_file(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()),
        Some("pem" | "crt" | "cer" | "cert")
    )
}

fn collect(dir: &Path, recursive: bool, files: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
    paths.sort();
    for path in paths {
        if files.len() >= MAX_FILES {
            return;
        }
        let Ok(link) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        // Links are how the public authority list is laid out, and how
        // a folder could lead back to itself.
        if link.file_type().is_symlink() {
            continue;
        }
        if link.is_dir() {
            if recursive {
                collect(&path, true, files);
            }
        } else if link.is_file() && link.len() <= MAX_FILE && looks_like_certificate_file(&path) {
            files.push(path);
        }
    }
}

fn candidates(host: &dyn Host) -> Vec<PathBuf> {
    let mut files = Vec::new();
    // Not recursive: the links to the public authorities are skipped, the
    // bundle of them is skipped by name below, a machine's own
    // certificate stays.
    collect(&host.at("/etc/ssl/certs"), false, &mut files);
    collect(&host.at("/etc/ssl"), false, &mut files);
    for dir in [
        "/usr/local/share/ca-certificates",
        "/etc/nginx",
        "/etc/apache2",
        "/etc/zernel",
        "/etc/pki/tls/certs",
    ] {
        collect(&host.at(dir), true, &mut files);
    }
    // Let's Encrypt keeps the current certificate behind links.
    if let Ok(entries) = std::fs::read_dir(host.at("/etc/letsencrypt/live")) {
        let mut dirs: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).collect();
        dirs.sort();
        for dir in dirs {
            let cert = dir.join("cert.pem");
            if cert.is_file() {
                files.push(cert);
            }
        }
    }
    files.retain(|path| path.file_name().and_then(|n| n.to_str()) != Some("ca-certificates.crt"));
    files.dedup();
    files
}

fn algorithm_of(cert: &X509) -> (String, Option<u32>) {
    let Ok(key) = cert.public_key() else {
        return ("unknown".into(), None);
    };
    let bits = Some(key.bits());
    match key.id() {
        Id::RSA => ("RSA".into(), bits),
        Id::DSA => ("DSA".into(), bits),
        Id::EC => ("ECDSA".into(), bits),
        Id::ED25519 => ("Ed25519".into(), None),
        Id::ED448 => ("Ed448".into(), None),
        _ => {
            for (name, kind) in [
                ("ML-DSA-44", KeyType::ML_DSA_44),
                ("ML-DSA-65", KeyType::ML_DSA_65),
                ("ML-DSA-87", KeyType::ML_DSA_87),
            ] {
                if key.is_a(kind) {
                    return (name.into(), None);
                }
            }
            ("unknown".into(), None)
        }
    }
}

fn expiry(cert: &X509) -> Option<chrono::DateTime<chrono::Utc>> {
    let epoch = Asn1Time::from_unix(0).ok()?;
    let diff = epoch.diff(cert.not_after()).ok()?;
    chrono::DateTime::from_timestamp(i64::from(diff.days) * 86_400 + i64::from(diff.secs), 0)
}

fn common_name(cert: &X509) -> Option<String> {
    cert.subject_name()
        .entries_by_nid(openssl::nid::Nid::COMMONNAME)
        .next()
        .and_then(|entry| entry.data().to_string().ok())
}

/// Every certificate found, and one finding that sums them up.
pub fn certificates(
    host: &dyn Host,
    now: chrono::DateTime<chrono::Utc>,
) -> (Option<Finding>, Vec<Asset>) {
    let mut assets = Vec::new();
    for path in candidates(host) {
        let Some(bytes) = crate::system::read_bounded(&path, true) else {
            continue;
        };
        let Ok(certs) = X509::stack_from_pem(&bytes) else {
            let _ = openssl::error::ErrorStack::get();
            continue;
        };
        for cert in certs {
            let (algorithm, bits) = algorithm_of(&cert);
            assets.push(Asset {
                kind: "certificate".into(),
                status: key_status(&algorithm, bits),
                algorithm,
                bits,
                location: host.shown(&path),
                owner: common_name(&cert),
                expires: expiry(&cert)
                    .map(|end| end.to_rfc3339_opts(chrono::SecondsFormat::Secs, true)),
            });
        }
    }
    if assets.is_empty() {
        return (None, assets);
    }
    let worst = assets
        .iter()
        .map(|a| a.status)
        .min()
        .unwrap_or(Status::Unknown);
    let classical = assets.iter().filter(|a| !a.status.is_protected()).count();
    let soon = now + chrono::Duration::days(90);
    let mut evidence: Vec<String> = assets
        .iter()
        .take(20)
        .map(|asset| {
            let size = asset
                .bits
                .map(|bits| format!("-{bits}"))
                .unwrap_or_default();
            let name = asset.owner.as_deref().unwrap_or("no name");
            let end = asset
                .expires
                .as_deref()
                .map(|e| &e[..10])
                .unwrap_or("unknown");
            let expired = asset
                .expires
                .as_deref()
                .and_then(|e| chrono::DateTime::parse_from_rfc3339(e).ok())
                .map(|e| e.with_timezone(&chrono::Utc));
            let note = match expired {
                Some(end) if end <= now => ", EXPIRED",
                Some(end) if end <= soon => ", expires within 90 days",
                _ => "",
            };
            format!(
                "{}{size}: {} ({name}, valid until {end}{note})",
                asset.algorithm, asset.location
            )
        })
        .collect();
    if assets.len() > 20 {
        evidence.push(format!("and {} more", assets.len() - 20));
    }
    let finding = Finding {
        id: "certificates".into(),
        area: "Certificates".into(),
        title: "Certificates on this machine".into(),
        status: worst,
        exposure: Exposure::Authentication,
        summary: if classical == 0 {
            format!("All {} certificates use post-quantum keys.", assets.len())
        } else if worst == Status::Weak {
            format!("{classical} of {} certificates use classical keys, and at least one is too weak to use today.", assets.len())
        } else {
            format!(
                "{classical} of {} certificates use classical keys.",
                assets.len()
            )
        },
        evidence,
        advice: if classical == 0 {
            "Nothing to do.".into()
        } else {
            "Reissue them with ML-DSA keys where your certificate authority, and the programs that read the certificate, support it. For an authority of your own, OpenSSL 3.5 can create such certificates.".into()
        },
        fix: None,
        fix_applied: false,
        waiting_on: None,
    };
    (Some(finding), assets)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::FakeHost;
    use openssl::hash::MessageDigest;
    use openssl::pkey::{PKey, Private};
    use openssl::rsa::Rsa;
    use openssl::x509::{X509Builder, X509NameBuilder};

    fn certificate(key: &PKey<Private>, name: &str, days: u32) -> String {
        let mut subject = X509NameBuilder::new().unwrap();
        subject.append_entry_by_text("CN", name).unwrap();
        let subject = subject.build();
        let mut builder = X509Builder::new().unwrap();
        builder.set_version(2).unwrap();
        builder.set_subject_name(&subject).unwrap();
        builder.set_issuer_name(&subject).unwrap();
        builder.set_pubkey(key).unwrap();
        builder
            .set_not_before(&Asn1Time::days_from_now(0).unwrap())
            .unwrap();
        builder
            .set_not_after(&Asn1Time::days_from_now(days).unwrap())
            .unwrap();
        builder.sign(key, MessageDigest::sha256()).unwrap();
        String::from_utf8(builder.build().to_pem().unwrap()).unwrap()
    }

    #[test]
    fn certificates_are_found_classified_and_dated() {
        let dir = tempfile::tempdir().unwrap();
        let host = FakeHost::new(dir.path());
        let rsa = PKey::from_rsa(Rsa::generate(2048).unwrap()).unwrap();
        let short = PKey::from_rsa(Rsa::generate(1024).unwrap()).unwrap();
        host.write(
            "/etc/ssl/certs/ssl-cert-snakeoil.pem",
            &certificate(&rsa, "zernel", 3650),
        );
        host.write(
            "/etc/nginx/tls/api.crt",
            &certificate(&rsa, "api.example", 30),
        );
        host.write(
            "/etc/ssl/certs/ca-certificates.crt",
            &certificate(&short, "a public authority", 3650),
        );
        host.write("/etc/ssl/certs/README.txt", "not a certificate");
        host.write(
            "/etc/nginx/tls/broken.pem",
            "-----BEGIN CERTIFICATE-----\nnot base64\n-----END CERTIFICATE-----\n",
        );
        // The public authorities are links, and are skipped.
        host.write(
            "/usr/share/ca-certificates/x.crt",
            &certificate(&short, "another authority", 3650),
        );
        #[cfg(unix)]
        std::os::unix::fs::symlink(
            host.at("/usr/share/ca-certificates/x.crt"),
            host.at("/etc/ssl/certs/x.pem"),
        )
        .unwrap();

        let now = chrono::Utc::now();
        let (finding, assets) = certificates(&host, now);
        let finding = finding.unwrap();
        assert_eq!(assets.len(), 2, "{:?}", assets);
        assert!(assets
            .iter()
            .all(|a| a.algorithm == "RSA" && a.bits == Some(2048)));
        assert_eq!(finding.status, Status::Vulnerable);
        assert!(finding.summary.starts_with("2 of 2"));
        let api = finding
            .evidence
            .iter()
            .find(|line| line.contains("api.example"))
            .unwrap();
        assert!(
            api.contains("/etc/nginx/tls/api.crt") && api.contains("expires within 90 days"),
            "{api}"
        );
        let own = finding
            .evidence
            .iter()
            .find(|line| line.contains("snakeoil"))
            .unwrap();
        assert!(!own.contains("90 days"));
        assert_eq!(
            crate::model::counts(&[], &assets, now).certificates_expiring,
            1
        );
    }

    #[test]
    fn a_short_key_is_weak_and_no_certificates_is_no_finding() {
        let dir = tempfile::tempdir().unwrap();
        let host = FakeHost::new(dir.path());
        assert!(certificates(&host, chrono::Utc::now()).0.is_none());
        let short = PKey::from_rsa(Rsa::generate(1024).unwrap()).unwrap();
        host.write("/etc/zernel/old.pem", &certificate(&short, "old", 10));
        assert_eq!(
            certificates(&host, chrono::Utc::now()).0.unwrap().status,
            Status::Weak
        );
    }
}
