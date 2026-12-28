// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! The pages of the console. Each one draws what the service reported
//! and hands back what the user asked for. None of them changes anything
//! itself.

pub mod changes;
pub mod dashboard;
pub mod findings;
pub mod inventory;

use zernel_pqcd::model::{Exposure, Finding};

/// A time of the service's, in this machine's time zone.
pub fn when(at: &str) -> String {
    chrono::DateTime::parse_from_rfc3339(at)
        .map(|time| {
            time.with_timezone(&chrono::Local)
                .format("%Y-%m-%d %H:%M")
                .to_string()
        })
        .unwrap_or_else(|_| at.to_string())
}

/// A time of the service's where room is short: the time of day if it
/// was today, the date otherwise.
pub fn brief(at: &str) -> String {
    brief_on(at, chrono::Local::now().date_naive())
}

fn brief_on(at: &str, today: chrono::NaiveDate) -> String {
    match chrono::DateTime::parse_from_rfc3339(at) {
        Ok(time) => {
            let local = time.with_timezone(&chrono::Local);
            if local.date_naive() == today {
                local.format("at %H:%M").to_string()
            } else {
                local.format("on %Y-%m-%d").to_string()
            }
        }
        Err(_) => at.to_string(),
    }
}

/// A date of the service's.
pub fn day(at: &str) -> String {
    chrono::DateTime::parse_from_rfc3339(at)
        .map(|time| {
            time.with_timezone(&chrono::Local)
                .format("%Y-%m-%d")
                .to_string()
        })
        .unwrap_or_else(|_| at.to_string())
}

/// What an attacker gains from breaking it.
pub fn at_stake(exposure: Exposure) -> &'static str {
    match exposure {
        Exposure::Confidentiality => "Secrecy of traffic",
        Exposure::Integrity => "Integrity of files",
        Exposure::Authentication => "Proof of identity",
    }
}

/// Where a finding stands with regard to a fix.
pub fn fix_state(finding: &Finding) -> &'static str {
    let protected = finding.status.is_protected();
    match (&finding.fix, finding.fix_applied, &finding.waiting_on) {
        (Some(_), true, _) => "In place",
        (Some(_), false, _) if !protected => "Available",
        (_, _, Some(_)) if !protected => "Waits on others",
        _ if protected => "None needed",
        _ => "By hand",
    }
}

/// The kind of a key or certificate, for people.
pub fn kind(kind: &str) -> &str {
    match kind {
        "ssh-host-key" => "SSH host key",
        "ssh-user-key" => "SSH user key",
        "ssh-authorized-key" => "SSH authorized key",
        "certificate" => "Certificate",
        other => other,
    }
}

pub fn plural(count: usize, one: &str, many: &str) -> String {
    if count == 1 {
        format!("1 {one}")
    } else {
        format!("{count} {many}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zernel_pqcd::model::Status;

    fn finding(status: Status, fix: bool, applied: bool, waiting: bool) -> Finding {
        Finding {
            id: "t".into(),
            area: "T".into(),
            title: "t".into(),
            status,
            exposure: Exposure::Confidentiality,
            summary: String::new(),
            evidence: vec![],
            advice: String::new(),
            fix: fix.then(|| "f".to_string()),
            fix_applied: applied,
            waiting_on: waiting.then(|| "upstream".to_string()),
        }
    }

    #[test]
    fn the_fix_column_says_where_a_finding_stands() {
        assert_eq!(
            fix_state(&finding(Status::Vulnerable, true, false, false)),
            "Available"
        );
        assert_eq!(
            fix_state(&finding(Status::Hybrid, true, true, false)),
            "In place"
        );
        assert_eq!(
            fix_state(&finding(Status::Vulnerable, false, false, true)),
            "Waits on others"
        );
        assert_eq!(
            fix_state(&finding(Status::Hybrid, false, false, false)),
            "None needed"
        );
        assert_eq!(
            fix_state(&finding(Status::Pqc, true, false, false)),
            "None needed"
        );
        assert_eq!(
            fix_state(&finding(Status::Weak, false, false, false)),
            "By hand"
        );
    }

    #[test]
    fn counts_and_times_read_naturally() {
        assert_eq!(plural(1, "finding", "findings"), "1 finding");
        assert_eq!(plural(3, "finding", "findings"), "3 findings");
        assert_eq!(when("not a time"), "not a time");
        assert_eq!(brief("not a time"), "not a time");
        let at = "2026-11-10T12:00:00Z";
        let that_day = chrono::DateTime::parse_from_rfc3339(at)
            .unwrap()
            .with_timezone(&chrono::Local)
            .date_naive();
        assert!(brief_on(at, that_day).starts_with("at "));
        assert!(brief_on(at, that_day.succ_opt().unwrap()).starts_with("on 2026-11-"));
        assert_eq!(kind("ssh-host-key"), "SSH host key");
        assert_eq!(kind("something-new"), "something-new");
    }
}
