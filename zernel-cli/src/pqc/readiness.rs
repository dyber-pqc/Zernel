// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! zernel pqc scan, report, inventory, fixes, fix, revert, history and
//! sign-models: the command line of the readiness daemon `zernel-pqcd`.
//!
//! The daemon does the looking and the changing. Where it cannot be
//! reached, a scan is made here with the caller's own rights, and root
//! can still apply or take out a fix directly: taking a fix out must
//! work on a machine where little else does.

use crate::pqc::keys::Store;
use crate::pqc::sign;
use anyhow::{anyhow, bail, Result};
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};
use zernel_pqcd::client::{self, Client};
use zernel_pqcd::fix::{self, Fix, Outcome, Scope};
use zernel_pqcd::model::{Finding, Report};
use zernel_pqcd::store::History;
use zernel_pqcd::system::RealHost;

const RULE: usize = 50;

fn is_root() -> bool {
    #[cfg(unix)]
    {
        // SAFETY: geteuid has no arguments and cannot fail.
        unsafe { libc::geteuid() == 0 }
    }
    #[cfg(not(unix))]
    {
        false
    }
}

fn denied(command: &str) -> anyhow::Error {
    anyhow!(
        "You are not authorised to do this. An administrator can run: sudo zernel pqc {command}"
    )
}

/// A time of the daemon's, for people.
fn when(at: &str) -> String {
    chrono::DateTime::parse_from_rfc3339(at)
        .map(|time| {
            time.with_timezone(&chrono::Utc)
                .format("%Y-%m-%d %H:%M UTC")
                .to_string()
        })
        .unwrap_or_else(|_| at.to_string())
}

/// The report from the daemon. Where there is no daemon: from a scan made
/// here, and true to say so.
async fn obtain(fresh: bool, command: &str) -> Result<(Report, bool)> {
    let asked = match Client::connect().await {
        Ok(client) if fresh => client.scan().await,
        Ok(client) => client.report().await,
        Err(error) => Err(error),
    };
    match asked {
        Ok(report) => Ok((report, false)),
        Err(client::Error::Denied(_)) => Err(denied(command)),
        Err(client::Error::Failed(message)) => bail!("{message}"),
        Err(client::Error::Unavailable(_)) => {
            let report =
                tokio::task::spawn_blocking(|| zernel_pqcd::scan::run(&RealHost::new())).await?;
            Ok((report, true))
        }
    }
}

fn direct_note() {
    eprintln!();
    eprintln!("Note: the readiness service (zernel-pqcd) is not running here, so this scan");
    eprintln!("was made directly and is not kept.");
    if !is_root() {
        eprintln!("Without root it cannot read the SSH server's settings or other users' keys.");
    }
}

fn print_finding(finding: &Finding) {
    println!("    [{}] {}", finding.status.label(), finding.title);
    println!("        {}", finding.summary);
    for line in &finding.evidence {
        println!("        - {line}");
    }
    if !finding.advice.is_empty() {
        println!("        What to do: {}", finding.advice);
    }
    if let Some(reason) = &finding.waiting_on {
        println!("        Waiting on: {reason}");
    }
    match &finding.fix {
        Some(id) if finding.fix_applied => {
            println!("        Fix in place. To undo: {}", fix::revert_command(id))
        }
        Some(id) if !finding.status.is_protected() => {
            println!("        Fix:        {}", fix::apply_command(id))
        }
        _ => {}
    }
}

fn print_report(report: &Report) {
    println!("Zernel post-quantum readiness");
    println!("{}", "=".repeat(RULE));
    println!("  Machine:    {}", report.hostname);
    println!("  Scanned:    {}", when(&report.scanned_at));
    println!("  Readiness:  {} of 100", report.score.value);
    println!(
        "              {} of {} weighted points are protected.",
        report.score.earned, report.score.possible
    );
    if report.score.waiting > 0 {
        println!(
            "              {} points wait on software that does not exist yet.",
            report.score.waiting
        );
    }
    let mut areas: Vec<&str> = Vec::new();
    for finding in &report.findings {
        if !areas.contains(&finding.area.as_str()) {
            areas.push(&finding.area);
        }
    }
    for area in areas {
        println!();
        println!("  {area}");
        for finding in report
            .findings
            .iter()
            .filter(|finding| finding.area == area)
        {
            print_finding(finding);
        }
    }
    println!();
    let counts = &report.counts;
    println!(
        "  Keys:          {} found, {} quantum-vulnerable or weak",
        counts.keys, counts.keys_vulnerable
    );
    println!(
        "  Certificates:  {} found, {} run out within 90 days",
        counts.certificates, counts.certificates_expiring
    );
    if counts.fixable > 0 {
        println!(
            "  Fixes:         {} findings have a fix. See: zernel pqc fixes",
            counts.fixable
        );
    }
}

/// `zernel pqc scan` (fresh) and `zernel pqc report` (the newest kept).
pub async fn report(fresh: bool, json: bool) -> Result<()> {
    let (report, direct) = obtain(fresh, if fresh { "scan" } else { "report" }).await?;
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print_report(&report);
    }
    if direct {
        direct_note();
    }
    Ok(())
}

/// `zernel pqc inventory`: every key and certificate of the newest scan.
pub async fn inventory(json: bool) -> Result<()> {
    let (report, direct) = obtain(false, "inventory").await?;
    if json {
        println!("{}", serde_json::to_string_pretty(&report.assets)?);
    } else {
        println!("Keys and certificates on {}", report.hostname);
        println!("{}", "=".repeat(RULE));
        if report.assets.is_empty() {
            println!("  None found.");
        }
        for asset in &report.assets {
            let size = asset
                .bits
                .map(|bits| format!("-{bits}"))
                .unwrap_or_default();
            println!(
                "  {:<19} {:<13} {:<19} {}",
                asset.kind,
                format!("{}{size}", asset.algorithm),
                asset.status.label(),
                asset.location
            );
            let mut notes = Vec::new();
            if let Some(owner) = &asset.owner {
                notes.push(format!("for {owner}"));
            }
            if let Some(end) = &asset.expires {
                notes.push(format!("valid until {}", &when(end)[..10]));
            }
            if !notes.is_empty() {
                println!("  {:<19} {}", "", notes.join(", "));
            }
        }
        println!();
        println!("  Scanned: {}", when(&report.scanned_at));
    }
    if direct {
        direct_note();
    }
    Ok(())
}

fn print_fix(fix: &Fix) {
    println!(
        "  {}{}",
        fix.id,
        if fix.applied { "  [in place]" } else { "" }
    );
    println!("      {}", fix.title);
    println!("      {}", fix.description);
    println!("      What it changes:");
    for change in &fix.changes {
        println!("        - {change}");
    }
    println!("      What may stop working: {}", fix.risk);
    println!("      Apply: {}", fix.apply_command);
    println!("      Undo:  {}", fix.revert_command);
}

/// The fixes, from the daemon or, without one, read here: listing them
/// changes nothing.
async fn catalog(command: &str) -> Result<Vec<Fix>> {
    let asked = match Client::connect().await {
        Ok(client) => client.fixes().await,
        Err(error) => Err(error),
    };
    match asked {
        Ok(fixes) => Ok(fixes),
        Err(client::Error::Denied(_)) => Err(denied(command)),
        Err(client::Error::Failed(message)) => bail!("{message}"),
        Err(client::Error::Unavailable(_)) => Ok(fix::catalog(&RealHost::new())),
    }
}

/// `zernel pqc fixes`.
pub async fn fixes(json: bool) -> Result<()> {
    let fixes = catalog("fixes").await?;
    if json {
        println!("{}", serde_json::to_string_pretty(&fixes)?);
        return Ok(());
    }
    println!("Fixes Zernel can apply, each with a way back");
    println!("{}", "=".repeat(RULE));
    for fix in &fixes {
        print_fix(fix);
        println!();
    }
    println!("  Whether a fix is needed on this machine: zernel pqc scan");
    Ok(())
}

fn print_outcome(outcome: &Outcome) {
    println!("{}", outcome.message);
    for step in &outcome.steps {
        println!("  - {step}");
    }
}

/// Apply or take out a system fix: through the daemon, or directly as
/// root where there is no daemon.
async fn change(id: &str, apply: bool) -> Result<Outcome> {
    let command = format!("{} {id}", if apply { "fix" } else { "revert" });
    let asked = match Client::connect().await {
        Ok(client) if apply => client.apply_fix(id).await,
        Ok(client) => client.revert_fix(id).await,
        Err(error) => Err(error),
    };
    match asked {
        Ok(outcome) => Ok(outcome),
        Err(client::Error::Denied(_)) => Err(denied(&command)),
        Err(client::Error::Failed(message)) => bail!("{message}"),
        Err(client::Error::Unavailable(_)) if is_root() => {
            let name = id.to_string();
            let outcome = tokio::task::spawn_blocking(move || {
                let host = RealHost::new();
                if apply {
                    fix::apply(&host, &name)
                } else {
                    fix::revert(&host, &name)
                }
            })
            .await?
            .map_err(|error| anyhow!("{error}"))?;
            eprintln!(
                "Note: the readiness service (zernel-pqcd) is not running here, so this was done"
            );
            eprintln!("directly and is not in the history.");
            Ok(outcome)
        }
        Err(client::Error::Unavailable(_)) => {
            bail!("The readiness service (zernel-pqcd) is not running here. As an administrator: sudo zernel pqc {command}")
        }
    }
}

/// `zernel pqc fix ID`.
pub async fn apply(id: &str, yes: bool) -> Result<()> {
    let fixes = catalog(&format!("fix {id}")).await?;
    let Some(fix) = fixes.iter().find(|fix| fix.id == id) else {
        bail!("There is no fix called {id}. See: zernel pqc fixes");
    };
    if fix.scope == Scope::User {
        bail!(
            "This one works on your own files, so it has its own command: {}",
            fix.apply_command
        );
    }
    print_fix(fix);
    println!();
    if !yes {
        if !std::io::stdin().is_terminal() {
            bail!("Not applied. To apply a fix without being asked, add --yes.");
        }
        print!("Apply this fix? [y/N] ");
        std::io::stdout().flush()?;
        let mut answer = String::new();
        std::io::stdin().read_line(&mut answer)?;
        if !matches!(answer.trim(), "y" | "Y" | "yes" | "Yes") {
            println!("Not applied.");
            return Ok(());
        }
    }
    let outcome = change(id, true).await?;
    print_outcome(&outcome);
    if outcome.changed {
        println!("To undo: {}", fix.revert_command);
    }
    Ok(())
}

/// `zernel pqc revert ID`. Not asked about: it puts back what was there.
pub async fn revert(id: &str) -> Result<()> {
    match fix::check(id) {
        Ok(()) => {}
        Err(fix::Error::Unknown(_)) => bail!("There is no fix called {id}. See: zernel pqc fixes"),
        Err(_) => bail!(
            "This one works on your own files, so it has its own command: {}",
            fix::revert_command(id)
        ),
    }
    let outcome = change(id, false).await?;
    print_outcome(&outcome);
    Ok(())
}

fn print_history(history: &History) {
    println!("Readiness history, newest first");
    println!("{}", "=".repeat(RULE));
    println!("  Scans");
    if history.scores.is_empty() {
        println!("    None yet. Make one with: zernel pqc scan");
    }
    for point in &history.scores {
        println!(
            "    {}   {:>3} of 100   {} of {} findings protected",
            when(&point.at),
            point.score,
            point.protected,
            point.findings
        );
    }
    println!();
    println!("  Changes");
    if history.actions.is_empty() {
        println!("    None.");
    }
    for action in &history.actions {
        println!(
            "    {}   {} {}: {} (asked for by user id {})",
            when(&action.at),
            action.action,
            action.fix,
            if action.ok { "done" } else { "FAILED" },
            action.uid
        );
        println!("        {}", action.message);
    }
}

/// `zernel pqc history`.
pub async fn history(limit: u32, json: bool) -> Result<()> {
    let asked = match Client::connect().await {
        Ok(client) => client.history(limit).await,
        Err(error) => Err(error),
    };
    let history = match asked {
        Ok(history) => history,
        Err(client::Error::Denied(_)) => return Err(denied("history")),
        Err(client::Error::Failed(message)) => bail!("{message}"),
        Err(client::Error::Unavailable(_)) => {
            bail!("The readiness service (zernel-pqcd) is not running here, and it is what keeps the history.")
        }
    };
    if json {
        println!("{}", serde_json::to_string_pretty(&history)?);
    } else {
        print_history(&history);
    }
    Ok(())
}

/// What `sign_models` did, as lines to print and a count.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Signed {
    pub lines: Vec<String>,
    pub changed: usize,
}

/// A model `zernel model save` has stored.
#[derive(Debug, PartialEq)]
struct Saved {
    label: String,
    folder: PathBuf,
    /// The origin noted when it was saved.
    origin: Option<serde_json::Value>,
    /// The digest of the files as they were saved.
    content_sha256: Option<String>,
}

/// The models `zernel model save` has stored under `dir`. The same
/// reading of `registry.json` as the scan's.
fn saved_models(dir: &Path) -> Vec<Saved> {
    let Ok(text) = std::fs::read_to_string(dir.join("registry.json")) else {
        return Vec::new();
    };
    let entries: Vec<serde_json::Value> = serde_json::from_str(&text).unwrap_or_default();
    entries
        .iter()
        .filter_map(|entry| {
            let (name, tag) = (entry["name"].as_str()?, entry["tag"].as_str()?);
            let plain = |part: &str| {
                !part.is_empty() && !part.contains(['/', '\\']) && !part.starts_with('.')
            };
            (plain(name) && plain(tag)).then(|| Saved {
                label: format!("{name}:{tag}"),
                folder: dir.join(name).join(tag),
                origin: entry.get("origin").filter(|o| o.is_object()).cloned(),
                content_sha256: entry["content_sha256"].as_str().map(str::to_string),
            })
        })
        .collect()
}

/// Sign every saved model that has no signature, or, with `remove`, take
/// away the signatures this key made. Signatures of other keys are never
/// touched.
pub fn sign_models(store: &Store, key: &str, remove: bool, models: &Path) -> Result<Signed> {
    let mut done = Signed::default();
    let saved = saved_models(models);
    if saved.is_empty() {
        done.lines
            .push("No saved models. Save one with: zernel model save <path>".into());
        return Ok(done);
    }
    if remove {
        let mine = store.load_public(key)?.sign_id()?;
        for Saved { label, folder, .. } in saved {
            match sign::signer_of(&folder) {
                Ok(signer) if signer == mine => {
                    std::fs::remove_file(sign::signature_path(&folder))?;
                    done.changed += 1;
                    done.lines.push(format!("{label}: signature removed"));
                }
                Ok(_) => done
                    .lines
                    .push(format!("{label}: signed with another key, left alone")),
                Err(_) => done.lines.push(format!("{label}: no signature")),
            }
        }
        return Ok(done);
    }
    let private = store.load_private(key)?;
    for model in saved {
        let Saved {
            label,
            folder,
            origin,
            content_sha256,
        } = model;
        if !folder.is_dir() {
            done.lines
                .push(format!("{label}: its folder is missing, skipped"));
        } else if sign::signer_of(&folder).is_ok() {
            done.lines
                .push(format!("{label}: already signed, left alone"));
        } else {
            let content = sign::Content::read(&folder, crate::pqc::ossl::Hash::Sha256)?;
            if content_sha256.is_some_and(|saved| content.digest().ok().as_ref() != Some(&saved)) {
                // The origin describes the files as they were saved, and
                // these are others.
                done.lines.push(format!(
                    "{label}: its files are not the ones that were saved, skipped. Save it again."
                ));
                continue;
            }
            // The origin goes inside what is signed, as it does when
            // `zernel model save` signs.
            let (_, files) = sign::sign_content(&folder, &private, origin, Some(content))?;
            done.changed += 1;
            done.lines.push(format!("{label}: signed, {files} files"));
        }
    }
    Ok(done)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pqc::keys::{PrivateKeys, LEVEL_3};
    use crate::pqc::ossl;

    #[test]
    fn times_are_shown_in_utc() {
        assert_eq!(when("2026-11-10T19:05:00+01:00"), "2026-11-10 18:05 UTC");
        assert_eq!(when("not a time"), "not a time");
    }

    #[test]
    fn only_plain_model_names_are_followed() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("registry.json"),
            r#"[{"name":"llama","tag":"v1","origin":{"run":{"id":"exp-1"}}},{"name":"../../etc","tag":"x"},{"name":"a","tag":".."},{"name":"b"}]"#,
        )
        .unwrap();
        let saved = saved_models(dir.path());
        assert_eq!(saved.len(), 1);
        assert_eq!(
            saved[0],
            Saved {
                label: "llama:v1".to_string(),
                folder: dir.path().join("llama").join("v1"),
                origin: Some(serde_json::json!({"run": {"id": "exp-1"}})),
                content_sha256: None,
            }
        );
    }

    #[test]
    fn unsigned_models_are_signed_and_only_our_signatures_removed() {
        if !ossl::post_quantum_available() {
            eprintln!("skipped: this OpenSSL has no ML-DSA");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let store = Store::at(dir.path().join("keys"));
        store
            .save("default", &PrivateKeys::generate(LEVEL_3).unwrap(), false)
            .unwrap();
        store
            .save("other", &PrivateKeys::generate(LEVEL_3).unwrap(), false)
            .unwrap();
        let models = dir.path().join("models");
        for (name, tag) in [("llama", "v1"), ("llama", "v2"), ("bert", "base")] {
            let folder = models.join(name).join(tag);
            std::fs::create_dir_all(&folder).unwrap();
            std::fs::write(folder.join("weights.bin"), format!("{name} {tag}")).unwrap();
        }
        std::fs::write(
            models.join("registry.json"),
            r#"[{"name":"llama","tag":"v1"},{"name":"llama","tag":"v2"},{"name":"bert","tag":"base"},{"name":"gone","tag":"x"}]"#,
        )
        .unwrap();
        // One is already signed, by somebody else's key.
        sign::sign(
            &models.join("bert/base"),
            &store.load_private("other").unwrap(),
        )
        .unwrap();

        let done = sign_models(&store, "default", false, &models).unwrap();
        assert_eq!(done.changed, 2, "{:?}", done.lines);
        assert!(done
            .lines
            .contains(&"bert:base: already signed, left alone".to_string()));
        assert!(done
            .lines
            .contains(&"gone:x: its folder is missing, skipped".to_string()));
        let public = store.load_public("default").unwrap();
        assert!(sign::verify(&models.join("llama/v1"), &public).is_ok());
        assert_eq!(
            sign_models(&store, "default", false, &models)
                .unwrap()
                .changed,
            0
        );

        // A model changed after signing no longer verifies.
        std::fs::write(models.join("llama/v2/weights.bin"), "tampered").unwrap();
        assert!(sign::verify(&models.join("llama/v2"), &public).is_err());

        let undone = sign_models(&store, "default", true, &models).unwrap();
        assert_eq!(undone.changed, 2, "{:?}", undone.lines);
        assert!(!sign::signature_path(&models.join("llama/v1")).exists());
        assert!(sign::signature_path(&models.join("bert/base")).exists());
        assert!(sign_models(&store, "nobody", false, &models).is_err());
    }
}
