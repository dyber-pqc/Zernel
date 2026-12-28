// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! What a scan reports. This is the daemon's interface to the `zernel`
//! command and to the desktop apps, as JSON: keep it stable, and add
//! fields rather than change them.

use serde::{Deserialize, Serialize};

pub const REPORT_VERSION: u32 = 1;

/// Where a piece of cryptography stands. The names and their order follow
/// the status language of the design (green, blue, amber, red).
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// Broken or too short today, with or without quantum computers.
    Weak,
    /// RSA or elliptic curves alone: fine today, breakable by a large
    /// quantum computer.
    Vulnerable,
    /// Not determined, with the reason in the finding.
    Unknown,
    /// A post-quantum and a classical algorithm used together.
    Hybrid,
    /// Post-quantum algorithms only.
    Pqc,
}

impl Status {
    pub fn is_protected(self) -> bool {
        matches!(self, Status::Hybrid | Status::Pqc)
    }

    /// The label shown to people.
    pub fn label(self) -> &'static str {
        match self {
            Status::Weak => "Weak today",
            Status::Vulnerable => "Quantum-vulnerable",
            Status::Unknown => "Not determined",
            Status::Hybrid => "Hybrid PQC",
            Status::Pqc => "PQC",
        }
    }
}

/// What an attacker gains from breaking it. This decides how much a
/// finding weighs.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Exposure {
    /// Secrecy of data: traffic can be recorded today and decrypted once
    /// a quantum computer exists. The urgent kind.
    Confidentiality,
    /// Integrity or origin of something stored: signed models, packages.
    Integrity,
    /// Proof of identity when a connection is made. At risk only from the
    /// day a quantum computer exists.
    Authentication,
}

impl Exposure {
    pub fn weight(self) -> u32 {
        match self {
            Exposure::Confidentiality => 3,
            Exposure::Integrity => 2,
            Exposure::Authentication => 1,
        }
    }
}

/// One thing the scan looked at and what it concluded.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Finding {
    /// Stable name, for example "ssh.server.kex".
    pub id: String,
    /// "SSH", "TLS", "Certificates", "Models", "Packages", "VPN".
    pub area: String,
    pub title: String,
    pub status: Status,
    pub exposure: Exposure,
    /// One sentence: what was found.
    pub summary: String,
    /// What was measured, line by line.
    pub evidence: Vec<String>,
    /// What to do about it.
    pub advice: String,
    /// The fix that addresses it, if Zernel has one (see `fix::catalog`).
    pub fix: Option<String>,
    /// That fix is in place now.
    pub fix_applied: bool,
    /// Why nothing can be done yet, when that is so: the software that
    /// would be needed does not exist.
    pub waiting_on: Option<String>,
}

/// One key or certificate found on the machine, for the inventory.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct Asset {
    /// "ssh-host-key", "ssh-user-key", "ssh-authorized-key", "certificate".
    pub kind: String,
    /// "RSA", "ECDSA", "Ed25519", "DSA", "ML-DSA-65", ...
    pub algorithm: String,
    /// Key size in bits, where the algorithm has one.
    pub bits: Option<u32>,
    pub status: Status,
    /// File it was found in.
    pub location: String,
    /// The account it belongs to, or what the certificate names.
    pub owner: Option<String>,
    /// For certificates: the last day of validity, as RFC 3339.
    pub expires: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct Score {
    /// 0 to 100.
    pub value: u32,
    pub earned: u32,
    pub possible: u32,
    /// Points that cannot be earned yet, because the fix does not exist.
    pub waiting: u32,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub findings: u32,
    pub protected: u32,
    pub vulnerable: u32,
    pub weak: u32,
    pub unknown: u32,
    /// Vulnerable or weak findings that a Zernel fix addresses.
    pub fixable: u32,
    pub keys: u32,
    pub keys_vulnerable: u32,
    pub certificates: u32,
    /// Certificates that expire within 90 days.
    pub certificates_expiring: u32,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Report {
    pub version: u32,
    pub scanned_at: String,
    pub hostname: String,
    pub score: Score,
    pub counts: Counts,
    pub findings: Vec<Finding>,
    pub assets: Vec<Asset>,
}

/// Text taken from files, such as the name in a certificate, can hold
/// anything. What goes into a report is shown in terminals and windows:
/// no control characters, nothing that reorders the line, and an end.
pub fn printable(text: &str) -> String {
    let reorders = |c: char| matches!(c, '\u{200e}' | '\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}');
    let mut out: String = text
        .chars()
        .filter(|c| !c.is_control() && !reorders(*c))
        .take(300)
        .collect();
    if text.chars().count() > 300 {
        out.push_str("...");
    }
    out
}

/// The readiness score: the share of weighted findings that are protected
/// (hybrid or post-quantum). A finding weighs 3 if secrecy depends on it,
/// 2 for integrity, 1 for authentication. Findings that could not be
/// determined are left out. Findings nothing can be done about yet count
/// against the score like any other: the machine is not ready there.
pub fn score(findings: &[Finding]) -> Score {
    let (mut earned, mut possible, mut waiting) = (0, 0, 0);
    for finding in findings {
        if finding.status == Status::Unknown {
            continue;
        }
        let weight = finding.exposure.weight();
        possible += weight;
        if finding.status.is_protected() {
            earned += weight;
        } else if finding.waiting_on.is_some() {
            waiting += weight;
        }
    }
    // Rounded to the nearest whole number. Nothing to judge is 0, not 100.
    let value = (100 * earned + possible / 2)
        .checked_div(possible)
        .unwrap_or(0);
    Score {
        value,
        earned,
        possible,
        waiting,
    }
}

pub fn counts(
    findings: &[Finding],
    assets: &[Asset],
    now: chrono::DateTime<chrono::Utc>,
) -> Counts {
    let mut counts = Counts {
        findings: findings.len() as u32,
        ..Counts::default()
    };
    for finding in findings {
        match finding.status {
            Status::Hybrid | Status::Pqc => counts.protected += 1,
            Status::Vulnerable => counts.vulnerable += 1,
            Status::Weak => counts.weak += 1,
            Status::Unknown => counts.unknown += 1,
        }
        if !finding.status.is_protected()
            && finding.status != Status::Unknown
            && finding.fix.is_some()
        {
            counts.fixable += 1;
        }
    }
    let soon = now + chrono::Duration::days(90);
    for asset in assets {
        if asset.kind == "certificate" {
            counts.certificates += 1;
            let expiring = asset
                .expires
                .as_deref()
                .and_then(|text| chrono::DateTime::parse_from_rfc3339(text).ok())
                .is_some_and(|end| end.with_timezone(&chrono::Utc) <= soon);
            if expiring {
                counts.certificates_expiring += 1;
            }
        } else {
            counts.keys += 1;
            if !asset.status.is_protected() {
                counts.keys_vulnerable += 1;
            }
        }
    }
    counts
}

/// Classify a key by algorithm and size. This is about quantum computers
/// and about what is too short today; it says nothing about how the key
/// is stored or used.
pub fn key_status(algorithm: &str, bits: Option<u32>) -> Status {
    let name = algorithm.to_ascii_uppercase();
    if name.starts_with("ML-DSA") || name.starts_with("ML-KEM") || name.starts_with("SLH-DSA") {
        return Status::Pqc;
    }
    match name.as_str() {
        // NIST SP 800-131A: DSA is no longer approved for signing, and RSA
        // below 2048 bits is disallowed.
        "DSA" => Status::Weak,
        "RSA" if bits.is_some_and(|b| b < 2048) => Status::Weak,
        "RSA" | "ECDSA" | "ED25519" | "ED448" | "EC" | "X25519" | "X448" | "DH" => {
            Status::Vulnerable
        }
        _ => Status::Unknown,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn finding(status: Status, exposure: Exposure, waiting: bool, fix: bool) -> Finding {
        Finding {
            id: "t".into(),
            area: "T".into(),
            title: "t".into(),
            status,
            exposure,
            summary: String::new(),
            evidence: vec![],
            advice: String::new(),
            fix: fix.then(|| "f".to_string()),
            fix_applied: false,
            waiting_on: waiting.then(|| "upstream".to_string()),
        }
    }

    #[test]
    fn the_score_is_the_weighted_share_that_is_protected() {
        assert_eq!(score(&[]).value, 0);
        let all = [
            finding(Status::Hybrid, Exposure::Confidentiality, false, false), // 3 of 3
            finding(Status::Vulnerable, Exposure::Confidentiality, false, true), // 0 of 3
            finding(Status::Vulnerable, Exposure::Authentication, true, false), // 0 of 1, waiting
            finding(Status::Weak, Exposure::Integrity, false, false),         // 0 of 2
            finding(Status::Unknown, Exposure::Confidentiality, false, false), // left out
        ];
        let s = score(&all);
        assert_eq!((s.earned, s.possible, s.waiting), (3, 9, 1));
        assert_eq!(s.value, 33);
        assert_eq!(score(&all[..1]).value, 100);
        assert_eq!(score(&all[1..2]).value, 0);
    }

    #[test]
    fn counts_separate_keys_from_certificates() {
        let now = chrono::DateTime::parse_from_rfc3339("2026-11-10T00:00:00Z")
            .unwrap()
            .with_timezone(&chrono::Utc);
        let asset = |kind: &str, status, expires: Option<&str>| Asset {
            kind: kind.into(),
            algorithm: "RSA".into(),
            bits: Some(2048),
            status,
            location: "/x".into(),
            owner: None,
            expires: expires.map(str::to_string),
        };
        let assets = [
            asset("ssh-host-key", Status::Vulnerable, None),
            asset("ssh-user-key", Status::Pqc, None),
            asset(
                "certificate",
                Status::Vulnerable,
                Some("2026-12-01T00:00:00Z"),
            ),
            asset(
                "certificate",
                Status::Vulnerable,
                Some("2028-01-01T00:00:00Z"),
            ),
        ];
        let findings = [
            finding(Status::Vulnerable, Exposure::Confidentiality, false, true),
            finding(Status::Vulnerable, Exposure::Authentication, true, false),
            finding(Status::Hybrid, Exposure::Confidentiality, false, true),
        ];
        let c = counts(&findings, &assets, now);
        assert_eq!((c.keys, c.keys_vulnerable), (2, 1));
        assert_eq!((c.certificates, c.certificates_expiring), (2, 1));
        assert_eq!(
            (c.findings, c.protected, c.vulnerable, c.fixable),
            (3, 1, 2, 1)
        );
    }

    #[test]
    fn text_from_files_is_made_safe_to_show() {
        assert_eq!(printable("api.example"), "api.example");
        assert_eq!(
            printable("evil\x1b[2J\nname\u{202e}txt.exe"),
            "evil[2Jnametxt.exe"
        );
        assert_eq!(printable(&"x".repeat(400)).len(), 303);
    }

    #[test]
    fn keys_are_classified_by_algorithm_and_size() {
        assert_eq!(key_status("RSA", Some(1024)), Status::Weak);
        assert_eq!(key_status("RSA", Some(3072)), Status::Vulnerable);
        assert_eq!(key_status("DSA", Some(1024)), Status::Weak);
        assert_eq!(key_status("Ed25519", None), Status::Vulnerable);
        assert_eq!(key_status("ECDSA", Some(256)), Status::Vulnerable);
        assert_eq!(key_status("ML-DSA-65", None), Status::Pqc);
        assert_eq!(key_status("something-new", None), Status::Unknown);
    }
}
