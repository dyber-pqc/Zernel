// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! Saved models, package signatures and WireGuard tunnels.

use crate::model::{Exposure, Finding, Status};
use crate::system::{accounts, Host};

pub const SIGN_MODELS_FIX: &str = "sign-models";

/// How many of one user's saved models are looked at.
const MAX_MODELS_PER_USER: usize = 1000;

/// Models saved with `zernel model save`, and whether each has an ML-DSA
/// signature made with `zernel pqc sign`. The signature is looked at, not
/// checked: checking means hashing the whole model, which
/// `zernel pqc verify` does.
pub fn models(host: &dyn Host) -> Option<Finding> {
    let mut signed = Vec::new();
    let mut unsigned = Vec::new();
    for (user, home) in accounts(host) {
        // These folders belong to users, and this may be running as root:
        // links are not followed.
        let base = format!("{home}/.zernel/models");
        if !host.is_own_dir(&format!("{home}/.zernel")) || !host.is_own_dir(&base) {
            continue;
        }
        let Some(text) = host.read_owned(&format!("{base}/registry.json")) else {
            continue;
        };
        let Ok(entries) = serde_json::from_str::<Vec<serde_json::Value>>(&text) else {
            continue;
        };
        for entry in entries.into_iter().take(MAX_MODELS_PER_USER) {
            let (Some(name), Some(tag)) = (entry["name"].as_str(), entry["tag"].as_str()) else {
                continue;
            };
            // Names come from a file a user can write: keep them inside
            // the models folder.
            if [name, tag]
                .iter()
                .any(|part| part.is_empty() || part.contains('/') || part.starts_with('.'))
            {
                continue;
            }
            let label = format!("{name}:{tag} ({user})");
            let is_signed = host.is_own_dir(&format!("{base}/{name}"))
                && host
                    .read_owned(&format!("{base}/{name}/{tag}.zernel-sig"))
                    .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
                    .is_some_and(|json| json["format"] == "zernel-signature");
            if is_signed {
                signed.push(label);
            } else {
                unsigned.push(label);
            }
        }
    }
    let total = signed.len() + unsigned.len();
    if total == 0 {
        return None;
    }
    let mut evidence: Vec<String> = unsigned
        .iter()
        .take(20)
        .map(|m| format!("No signature: {m}"))
        .collect();
    if unsigned.len() > 20 {
        evidence.push(format!(
            "and {} more without a signature",
            unsigned.len() - 20
        ));
    }
    evidence.extend(
        signed
            .iter()
            .take(20)
            .map(|m| format!("ML-DSA signature present, not checked here: {m}")),
    );
    Some(Finding {
        id: "models.signatures".into(),
        area: "Models".into(),
        title: "Saved models: signatures".into(),
        status: if unsigned.is_empty() {
            Status::Pqc
        } else {
            Status::Weak
        },
        exposure: Exposure::Integrity,
        summary: if unsigned.is_empty() {
            format!("All {total} saved models have an ML-DSA signature.")
        } else {
            format!("{} of {total} saved models have no signature, so a change to them would go unnoticed.", unsigned.len())
        },
        evidence,
        advice: if unsigned.is_empty() {
            "To check a signature: zernel pqc verify <model>.".into()
        } else {
            "Sign them with your key: zernel pqc sign-models.".into()
        },
        fix: (!unsigned.is_empty()).then(|| SIGN_MODELS_FIX.to_string()),
        fix_applied: false,
        waiting_on: None,
    })
}

/// How the system verifies the software it installs.
pub fn packages(host: &dyn Host) -> Option<Finding> {
    if !host.exists("/etc/apt") {
        return None;
    }
    let mut keyrings = Vec::new();
    for dir in [
        "/etc/apt/trusted.gpg.d",
        "/etc/apt/keyrings",
        "/usr/share/keyrings",
    ] {
        if let Ok(entries) = std::fs::read_dir(host.at(dir)) {
            keyrings.extend(
                entries
                    .flatten()
                    .filter_map(|e| e.file_name().into_string().ok())
                    .filter(|name| {
                        name.ends_with(".gpg") || name.ends_with(".asc") || name.ends_with(".pgp")
                    }),
            );
        }
    }
    keyrings.sort();
    keyrings.dedup();
    Some(Finding {
        id: "packages.signatures".into(),
        area: "Packages".into(),
        title: "Software packages: signatures".into(),
        status: Status::Vulnerable,
        exposure: Exposure::Integrity,
        summary: "Packages are verified with OpenPGP signatures, which use classical algorithms.".into(),
        evidence: vec![format!("{} OpenPGP keyrings are trusted for packages", keyrings.len())],
        advice: "Nothing can be done yet. Packages are verified when they are installed, so recorded downloads are not at risk.".into(),
        fix: None,
        fix_applied: false,
        waiting_on: Some("The package archive has no post-quantum signatures yet.".into()),
    })
}

/// WireGuard agrees keys with an elliptic curve. A preshared key per peer
/// is its answer to a recording being decrypted later.
pub fn wireguard(host: &dyn Host) -> Option<Finding> {
    let entries = std::fs::read_dir(host.at("/etc/wireguard")).ok()?;
    let mut names: Vec<String> = entries
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|name| name.ends_with(".conf"))
        .collect();
    names.sort();
    let (mut peers, mut without) = (0, 0);
    let mut evidence = Vec::new();
    for name in &names {
        let Some(text) = host.read(&format!("/etc/wireguard/{name}")) else {
            continue;
        };
        let (mut tunnel_peers, mut tunnel_without) = (0, 0);
        let mut in_peer = false;
        let mut has_key = false;
        let close = |in_peer: bool, has_key: bool, peers: &mut u32, without: &mut u32| {
            if in_peer {
                *peers += 1;
                if !has_key {
                    *without += 1;
                }
            }
        };
        for line in text.lines() {
            let line = line.split('#').next().unwrap_or("").trim();
            if line.starts_with('[') {
                close(in_peer, has_key, &mut tunnel_peers, &mut tunnel_without);
                in_peer = line.eq_ignore_ascii_case("[peer]");
                has_key = false;
            } else if line.to_ascii_lowercase().starts_with("presharedkey") {
                has_key = true;
            }
        }
        close(in_peer, has_key, &mut tunnel_peers, &mut tunnel_without);
        peers += tunnel_peers;
        without += tunnel_without;
        let tunnel = name.trim_end_matches(".conf");
        evidence.push(format!(
            "{tunnel}: {tunnel_without} of {tunnel_peers} peers without a preshared key"
        ));
    }
    if peers == 0 {
        return None;
    }
    Some(Finding {
        id: "vpn.wireguard".into(),
        area: "VPN".into(),
        title: "WireGuard: preshared keys".into(),
        status: if without == 0 {
            Status::Hybrid
        } else {
            Status::Vulnerable
        },
        exposure: Exposure::Confidentiality,
        summary: if without == 0 {
            "Every WireGuard peer has a preshared key, which protects recorded traffic.".into()
        } else {
            format!("{without} of {peers} WireGuard peers have no preshared key, so their traffic can be recorded now and decrypted later.")
        },
        evidence,
        advice: if without == 0 {
            "Nothing to do.".into()
        } else {
            "Give each peer a preshared key: make one with `wg genpsk` and set PresharedKey on both ends.".into()
        },
        fix: None,
        fix_applied: false,
        waiting_on: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::FakeHost;

    const PASSWD: &str =
        "root:x:0:0:root:/root:/bin/bash\nada:x:1000:1000:Ada:/home/ada:/bin/bash\n";

    #[test]
    fn models_are_counted_by_signature() {
        let dir = tempfile::tempdir().unwrap();
        let host = FakeHost::new(dir.path());
        host.write("/etc/passwd", PASSWD);
        assert!(models(&host).is_none());
        host.write(
            "/home/ada/.zernel/models/registry.json",
            r#"[{"name":"llama","tag":"v1"},{"name":"llama","tag":"v2"},{"name":"old","tag":"x"},{"name":"../../etc","tag":"passwd"}]"#,
        );
        host.write(
            "/home/ada/.zernel/models/llama/v1.zernel-sig",
            r#"{"format":"zernel-signature","version":2}"#,
        );
        host.write(
            "/home/ada/.zernel/models/old/x.zernel-sig",
            r#"{"version":"1.0","file_hash":"ab"}"#,
        );
        let finding = models(&host).unwrap();
        assert_eq!(finding.status, Status::Weak);
        assert!(finding.summary.starts_with("2 of 3"));
        assert_eq!(finding.fix.as_deref(), Some(SIGN_MODELS_FIX));
        assert!(finding
            .evidence
            .contains(&"No signature: llama:v2 (ada)".to_string()));
        assert!(finding
            .evidence
            .contains(&"No signature: old:x (ada)".to_string()));

        host.write(
            "/home/ada/.zernel/models/llama/v2.zernel-sig",
            r#"{"format":"zernel-signature"}"#,
        );
        host.write(
            "/home/ada/.zernel/models/old/x.zernel-sig",
            r#"{"format":"zernel-signature"}"#,
        );
        let finding = models(&host).unwrap();
        assert_eq!((finding.status, finding.fix), (Status::Pqc, None));
    }

    #[cfg(unix)]
    #[test]
    fn a_linked_models_folder_is_not_followed() {
        use std::os::unix::fs::symlink;
        let dir = tempfile::tempdir().unwrap();
        let host = FakeHost::new(dir.path());
        host.write(
            "/etc/passwd",
            "ada:x:1000:1000:Ada:/home/ada:/bin/bash\nmal:x:1001:1001::/home/mal:/bin/bash\n",
        );
        host.write(
            "/home/ada/.zernel/models/registry.json",
            r#"[{"name":"secret-project","tag":"v1"}]"#,
        );
        // mal points at ada's list, once by folder and once by file.
        std::fs::create_dir_all(host.at("/home/mal")).unwrap();
        symlink(host.at("/home/ada/.zernel"), host.at("/home/mal/.zernel")).unwrap();
        let finding = models(&host).unwrap();
        assert_eq!(finding.evidence, ["No signature: secret-project:v1 (ada)"]);

        std::fs::remove_file(host.at("/home/mal/.zernel")).unwrap();
        std::fs::create_dir_all(host.at("/home/mal/.zernel/models")).unwrap();
        symlink(
            host.at("/home/ada/.zernel/models/registry.json"),
            host.at("/home/mal/.zernel/models/registry.json"),
        )
        .unwrap();
        assert_eq!(models(&host).unwrap().evidence.len(), 1);
    }

    #[test]
    fn packages_wait_on_the_archive() {
        let dir = tempfile::tempdir().unwrap();
        let host = FakeHost::new(dir.path());
        assert!(packages(&host).is_none());
        host.write(
            "/etc/apt/trusted.gpg.d/debian-archive-trixie-automatic.asc",
            "",
        );
        host.write("/usr/share/keyrings/nvidia-cuda.gpg", "");
        let finding = packages(&host).unwrap();
        assert_eq!(finding.status, Status::Vulnerable);
        assert!(finding.waiting_on.is_some());
        assert!(finding.evidence[0].starts_with("2 OpenPGP keyrings"));
    }

    #[test]
    fn wireguard_peers_need_a_preshared_key() {
        let dir = tempfile::tempdir().unwrap();
        let host = FakeHost::new(dir.path());
        assert!(wireguard(&host).is_none());
        host.write(
            "/etc/wireguard/wg0.conf",
            "[Interface]\nPrivateKey = x\n\n[Peer]\nPublicKey = a\nPresharedKey = k\n\n[Peer]\nPublicKey = b\n# PresharedKey = commented out\n",
        );
        let finding = wireguard(&host).unwrap();
        assert_eq!(finding.status, Status::Vulnerable);
        assert_eq!(
            finding.evidence,
            ["wg0: 1 of 2 peers without a preshared key"]
        );
        host.write(
            "/etc/wireguard/wg0.conf",
            "[Interface]\n[Peer]\nPresharedKey = k\n",
        );
        assert_eq!(wireguard(&host).unwrap().status, Status::Hybrid);
        host.write("/etc/wireguard/wg0.conf", "[Interface]\nPrivateKey = x\n");
        assert!(wireguard(&host).is_none());
    }
}
