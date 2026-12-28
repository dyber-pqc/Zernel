// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! Where a saved model came from, and the signature that covers it.
//!
//! `zernel model save` notes the origin of a model: the run that wrote
//! it, the script of that run and its hash, the commit, the settings and
//! the results. When the model is signed, that statement is inside what
//! the ML-DSA signature covers (`crate::pqc::sign`), so the files and the
//! account of how they were made are bound together and neither can be
//! changed afterwards without it showing.
//!
//! What a valid signature shows: these are the files, and this is the
//! statement, that the holder of a key signed. It does not show that the
//! statement is true, or that the model is any good.

use crate::experiments::context::Context;
use crate::experiments::report;
use crate::experiments::store::{Experiment, ExperimentStatus};
use crate::pqc::keys::{self, Kind, PrivateKeys, PublicKeys, Store};
use crate::pqc::{ossl, sign};
use anyhow::{anyhow, bail, Result};
use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// What `zernel model verify --json` prints. `schema` goes up when a
/// field is removed or changes meaning.
pub const SCHEMA: u32 = 1;

/// Some file systems keep the time a file was written only to a second or
/// two, rounded down. A file written at the start of a run can then seem
/// to be this much older than the run.
const CLOCK_SLACK_SECS: i64 = 2;

/// The origin of a saved model, as noted when it was saved.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct Origin {
    /// The program that wrote this statement.
    pub tool: String,
    /// The model as it was saved: `name:tag`.
    pub model: String,
    pub saved_at: String,
    /// The run that wrote the model, when one is known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<RunOrigin>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct RunOrigin {
    pub id: String,
    pub name: String,
    /// How the run was tied to the model. "named": whoever saved the model
    /// named the run. "found": the model was last written in the folder
    /// of this run while it was going.
    pub link: String,
    pub state: String,
    pub started_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_secs: Option<f64>,
    /// The script as it was named when the run was started, without the
    /// folder of whoever ran it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script: Option<String>,
    /// SHA-256 of the script as it was when the run started.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub script_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_commit: Option<String>,
    /// Whether tracked files had changes that were not committed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub git_dirty: Option<bool>,
    /// The named arguments the script was started with.
    #[serde(default)]
    pub settings: BTreeMap<String, serde_json::Value>,
    /// The last value of each metric.
    #[serde(default)]
    pub metrics: BTreeMap<String, f64>,
}

fn stamp(time: DateTime<Utc>) -> String {
    time.to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

impl RunOrigin {
    /// The statement about `exp`, whose folder is `dir`.
    pub fn of(exp: &Experiment, dir: &Path, context: Option<&Context>, link: &str) -> Self {
        let script = exp.script.as_deref().map(|script| {
            let path = Path::new(script);
            match path.file_name() {
                // A script named with its whole path would carry the home
                // folder of whoever ran it into a statement others read.
                Some(name) if path.is_absolute() => name.to_string_lossy().to_string(),
                _ => script.replace('\\', "/"),
            }
        });
        RunOrigin {
            id: exp.id.clone(),
            name: exp.name.clone(),
            link: link.to_string(),
            state: report::state(exp, dir).label().to_string(),
            started_at: stamp(exp.created_at),
            finished_at: exp.finished_at.map(stamp),
            duration_secs: exp.duration_secs.filter(|d| d.is_finite()),
            script,
            script_sha256: context.and_then(|c| c.script_sha256.clone()),
            git_commit: exp.git_commit.clone(),
            git_dirty: context.and_then(|c| c.git_dirty),
            settings: exp
                .hyperparams
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
            metrics: exp
                .metrics
                .iter()
                .filter(|(_, v)| v.is_finite())
                .map(|(k, v)| (k.clone(), *v))
                .collect(),
        }
    }
}

/// The newest time any file of `path` was written.
pub fn newest_write(path: &Path) -> Option<SystemTime> {
    let meta = std::fs::metadata(path).ok()?;
    if meta.is_file() {
        return meta.modified().ok();
    }
    let mut newest = None;
    for entry in std::fs::read_dir(path).ok()?.flatten() {
        // Links to folders are not followed: they can lead anywhere.
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        let found = if kind.is_dir() {
            newest_write(&entry.path())
        } else {
            std::fs::metadata(entry.path())
                .ok()
                .filter(|m| m.is_file())
                .and_then(|m| m.modified().ok())
        };
        if found > newest {
            newest = found;
        }
    }
    newest
}

/// What looking for the run that wrote a model found.
pub enum Found<'a> {
    One(&'a Experiment, Context),
    None,
    /// This many runs fit, and nothing tells them apart.
    Several(usize),
}

/// The run that wrote `source`, among `runs`: the one that was started in
/// a folder holding `source` and was going when `source` was last written.
///
/// Nothing is guessed, because the answer ends up in a signed statement.
/// A file written after a run ended is not that run's, however soon
/// after. Where more than one run fits, none is chosen. Runs from before
/// the folder was noted, and runs that ended without saying when, never
/// fit.
pub fn find_run<'a>(
    source: &Path,
    runs: &'a [Experiment],
    context_of: impl Fn(&Experiment) -> Option<Context>,
    alive: impl Fn(&Experiment) -> bool,
    now: DateTime<Utc>,
) -> Found<'a> {
    let Ok(source) = std::fs::canonicalize(source) else {
        return Found::None;
    };
    let Some(written) = newest_write(&source).map(DateTime::<Utc>::from) else {
        return Found::None;
    };
    let slack = Duration::seconds(CLOCK_SLACK_SECS);
    // Runs in that folder that had not ended when the file was written,
    // with whether they had started by then.
    let mut going = Vec::new();
    let mut about_to_start = Vec::new();
    for exp in runs {
        let Some(context) = context_of(exp) else {
            continue;
        };
        if !context
            .folder()
            .is_some_and(|folder| source.starts_with(folder))
        {
            continue;
        }
        let ended = match exp.finished_at {
            Some(ended) => ended,
            None if exp.status == ExperimentStatus::Running && alive(exp) => now,
            None => continue,
        };
        if written > ended {
            continue;
        }
        if written >= exp.created_at {
            going.push((exp, context));
        } else if written >= exp.created_at - slack {
            about_to_start.push((exp, context));
        }
    }
    // A run that was going at that time explains the file. Only without
    // one is a coarse clock considered.
    let mut fitting = if going.is_empty() {
        about_to_start
    } else {
        going
    };
    match fitting.len() {
        0 => Found::None,
        1 => {
            let (exp, context) = fitting.remove(0);
            Found::One(exp, context)
        }
        several => Found::Several(several),
    }
}

/// A key of the key store that can check signatures.
pub struct KnownKey {
    pub name: String,
    /// True when the private key is here too: a key of the user's own.
    pub own: bool,
    pub id: String,
    pub public: PublicKeys,
}

/// The keys of `store` that signatures can be checked against.
pub fn known_keys(store: &Store) -> Vec<KnownKey> {
    store
        .list()
        .into_iter()
        .filter_map(|listed| {
            let (own, public) = match listed.kind {
                Kind::Pair(public) => (true, public),
                Kind::PublicOnly(public) => (false, public),
                _ => return None,
            };
            let id = public.sign_id().ok()?;
            Some(KnownKey {
                name: listed.name,
                own,
                id,
                public,
            })
        })
        .collect()
}

/// What can be said of a signature without checking it: who it names.
#[derive(Serialize, Debug, Clone, PartialEq, Eq)]
pub struct SignatureNote {
    pub algorithm: String,
    pub key_id: String,
    /// The name of that key in the key store, when it is there.
    pub key_name: Option<String>,
    /// True when it is a key of the user's own.
    pub own_key: bool,
}

/// The signature beside `folder`, as far as it can be read. Nothing is
/// checked here: this is for a list, and checking reads every file.
pub fn signature_note(folder: &Path, keys: &[KnownKey]) -> Option<SignatureNote> {
    let (key_id, algorithm) = sign::named_in(folder).ok()?;
    let known = keys.iter().find(|key| key.id == key_id);
    Some(SignatureNote {
        algorithm,
        key_id,
        key_name: known.map(|key| key.name.clone()),
        own_key: known.is_some_and(|key| key.own),
    })
}

#[derive(Serialize, Debug, Clone, PartialEq, Eq)]
pub struct SignatureReport {
    pub algorithm: String,
    pub key_id: String,
    pub key_name: Option<String>,
    pub own_key: bool,
    /// When it was signed, as the signer states it. Only from a signature
    /// that was checked.
    pub signed_at: Option<String>,
    /// How many files it covers. Only from a signature that was checked.
    pub files: Option<usize>,
}

/// What checking a saved model found.
#[derive(Serialize, Debug)]
pub struct Report {
    pub schema: u32,
    pub model: String,
    pub path: String,
    /// `valid`, `changed`, `invalid`, `unknown_signer`, `unsigned` or
    /// `unavailable`.
    pub state: &'static str,
    /// The finding in one sentence.
    pub message: String,
    /// For `changed`: what differs from what was signed.
    pub problems: Vec<String>,
    pub signature: Option<SignatureReport>,
    /// Where the model came from. From the signature when `origin_signed`
    /// is true, otherwise the note made on this machine when it was saved.
    pub origin: Option<serde_json::Value>,
    pub origin_signed: bool,
    /// Whether the run the origin names is among the runs recorded on
    /// this machine. Nothing when the origin names no run.
    pub run_known_here: Option<bool>,
}

impl Report {
    pub fn is_valid(&self) -> bool {
        self.state == "valid"
    }
}

/// True when this system can do ML-DSA at all.
pub fn signing_available() -> bool {
    keys::LEVELS
        .iter()
        .all(|level| ossl::supports(level.signature))
}

/// Check the signature of the saved model in `folder`.
///
/// `noted` is the origin the registry holds for it, shown where no
/// signature vouches for one. `public` is a public key file to check
/// against instead of the key store. `run_known` says whether a run id is
/// in the records of this machine.
pub fn check_model(
    label: &str,
    folder: &Path,
    noted: Option<&Origin>,
    store: &Store,
    public: Option<&Path>,
    run_known: impl Fn(&str) -> bool,
) -> Result<Report> {
    if !folder.is_dir() {
        bail!(
            "the folder of {label} is missing: {}. Save the model again.",
            folder.display()
        );
    }
    let noted = noted.and_then(|origin| serde_json::to_value(origin).ok());
    let known_run = |origin: &Option<serde_json::Value>| {
        origin
            .as_ref()
            .and_then(|o| o["run"]["id"].as_str())
            .map(&run_known)
    };
    let mut report = Report {
        schema: SCHEMA,
        model: label.to_string(),
        path: folder.display().to_string(),
        state: "unsigned",
        message: "Not signed.".into(),
        problems: Vec::new(),
        signature: None,
        run_known_here: known_run(&noted),
        origin: noted,
        origin_signed: false,
    };
    if !sign::signature_path(folder).exists() {
        return Ok(report);
    }
    if !signing_available() {
        report.state = "unavailable";
        report.message = format!(
            "There is a signature, and it cannot be checked here: {} has no ML-DSA. OpenSSL 3.5 or later is needed.",
            ossl::library_version()
        );
        return Ok(report);
    }
    let (key_id, algorithm) = match sign::named_in(folder) {
        Ok(named) => named,
        Err(error) => {
            report.state = "invalid";
            report.message = format!("The signature cannot be relied on: {error}.");
            return Ok(report);
        }
    };
    let mut signature = SignatureReport {
        algorithm,
        key_id: key_id.clone(),
        key_name: None,
        own_key: false,
        signed_at: None,
        files: None,
    };
    let signer = match public {
        Some(file) => {
            signature.key_name = Some(file.display().to_string());
            keys::read_public(file)?
        }
        None => match known_keys(store).into_iter().find(|key| key.id == key_id) {
            Some(key) => {
                signature.key_name = Some(key.name);
                signature.own_key = key.own;
                key.public
            }
            None => {
                report.state = "unknown_signer";
                report.message = format!(
                    "Signed by a key that is not in your key store (id {}). Nothing can be said about it without the signer's public key.",
                    keys::short(&key_id)
                );
                report.signature = Some(signature);
                return Ok(report);
            }
        },
    };
    let who = match (&signature.key_name, public) {
        (Some(name), None) => format!("key '{name}'"),
        (Some(file), Some(_)) => format!("the key in {file}"),
        (None, _) => "the key".to_string(),
    };
    match sign::check(folder, &signer) {
        Ok(outcome) => {
            let (signed, problems) = match outcome {
                sign::Outcome::Same(signed) => (signed, Vec::new()),
                sign::Outcome::Different { signed, problems } => (signed, problems),
            };
            signature.signed_at = Some(signed.signed_at);
            signature.files = Some(signed.files);
            // From here on the origin is the one the signature covers,
            // also when it covers none.
            report.run_known_here = known_run(&signed.origin);
            report.origin = signed.origin;
            report.origin_signed = true;
            if problems.is_empty() {
                report.state = "valid";
                report.message = format!("These are the files that {who} signed.");
            } else {
                report.state = "changed";
                report.message = format!(
                    "The signature of {who} is valid, but these are NOT the files that were signed."
                );
                report.problems = problems;
            }
        }
        Err(error) => {
            report.state = "invalid";
            report.message = format!("The signature cannot be relied on: {error}.");
        }
    }
    report.signature = Some(signature);
    Ok(report)
}

/// Sign the saved model in `folder` with `private`, its origin inside
/// what is signed. A signature another key made is replaced only when
/// `replace` says so. `content` is the model as hashed already, if it
/// was.
pub fn sign_model(
    folder: &Path,
    origin: Option<&Origin>,
    private: &PrivateKeys,
    replace: bool,
    content: Option<sign::Content>,
) -> Result<(PathBuf, usize)> {
    if !folder.is_dir() {
        bail!("the folder of the model is missing: {}", folder.display());
    }
    if let Ok((other, _)) = sign::named_in(folder) {
        let mine = private.public()?.sign_id()?;
        if other != mine && !replace {
            bail!(
                "it is signed by another key already (id {}). To put your signature in its place, pass --replace.",
                keys::short(&other)
            );
        }
    }
    let origin = match origin {
        Some(origin) => Some(serde_json::to_value(origin)?),
        None => None,
    };
    sign::sign_content(folder, private, origin, content)
}

/// The key `zernel model save` signs with, or why it does not sign.
pub enum Signing {
    With(String, PrivateKeys),
    /// Not signing, with the reason in words for the user.
    Without(String),
}

/// Decide whether a save signs. Asking for a key by name and not getting
/// it is an error, so that nothing is saved unsigned by surprise. Without
/// a name, the key `default` is used where it exists.
pub fn signing_for(store: &Store, key: Option<&str>, no_sign: bool) -> Result<Signing> {
    if no_sign {
        return Ok(Signing::Without("you passed --no-sign".into()));
    }
    let named = key.is_some();
    let name = key.unwrap_or("default");
    if !signing_available() {
        if named {
            return Err(ossl::unsupported(keys::LEVELS[0].signature));
        }
        return Ok(Signing::Without(format!(
            "{} has no ML-DSA. OpenSSL 3.5 or later is needed",
            ossl::library_version()
        )));
    }
    if !named && !store.private_path(name).exists() {
        return Ok(Signing::Without(
            "there is no signing key yet. Make one with: zernel pqc keygen".into(),
        ));
    }
    let private = store.load_private(name).map_err(|error| {
        anyhow!("the key '{name}' could not be used: {error}. To save without a signature, pass --no-sign.")
    })?;
    Ok(Signing::With(name.to_string(), private))
}

/// The lines `zernel model verify` prints for an origin.
pub fn origin_lines(origin: &serde_json::Value, run_known_here: Option<bool>) -> Vec<String> {
    let mut lines = Vec::new();
    let text = |value: &serde_json::Value| value.as_str().map(str::to_string);
    if let Some(saved) = text(&origin["saved_at"]) {
        let model = text(&origin["model"]).unwrap_or_default();
        let tool = text(&origin["tool"]).unwrap_or_default();
        lines.push(format!("Saved:    {model}, {saved}, by {tool}"));
    }
    let run = &origin["run"];
    let Some(id) = text(&run["id"]) else {
        lines.push("Run:      none on record. Nothing says how this model was made.".into());
        return lines;
    };
    let mut first = format!("Run:      {id}");
    if let Some(name) = text(&run["name"]) {
        first.push_str(&format!(" ({name})"));
    }
    if let Some(state) = text(&run["state"]) {
        first.push_str(&format!(", {state}"));
    }
    match run_known_here {
        Some(true) => first.push_str(", in the records of this machine"),
        Some(false) => first.push_str(", not in the records of this machine"),
        None => {}
    }
    lines.push(first);
    lines.push(match run["link"].as_str() {
        Some("named") => "          named by whoever saved the model".to_string(),
        _ => "          the model was last written in the folder of this run while it ran"
            .to_string(),
    });
    if let Some(script) = text(&run["script"]) {
        let hash = text(&run["script_sha256"])
            .map(|hash| format!(", SHA-256 {hash}"))
            .unwrap_or_default();
        lines.push(format!("Script:   {script}{hash}"));
    }
    if let Some(commit) = text(&run["git_commit"]) {
        let dirty = match run["git_dirty"].as_bool() {
            Some(true) => ", with changes that were not committed",
            Some(false) => ", with nothing uncommitted",
            None => "",
        };
        lines.push(format!("Commit:   {commit}{dirty}"));
    }
    // Settings are shown as they were given, results to four places.
    let pairs = |value: &serde_json::Value, between: &str, rounded: bool| {
        value.as_object().filter(|map| !map.is_empty()).map(|map| {
            map.iter()
                .map(|(k, v)| match v {
                    serde_json::Value::String(s) => format!("{k}{between}{s}"),
                    serde_json::Value::Number(n) => match n.as_f64() {
                        // A count such as an epoch is shown as one.
                        Some(f) if rounded && f.fract() != 0.0 => format!("{k}{between}{f:.4}"),
                        Some(f) if rounded => format!("{k}{between}{f:.0}"),
                        _ => format!("{k}{between}{n}"),
                    },
                    other => format!("{k}{between}{other}"),
                })
                .collect::<Vec<_>>()
                .join(", ")
        })
    };
    if let Some(settings) = pairs(&run["settings"], "=", false) {
        lines.push(format!("Settings: {settings}"));
    }
    if let Some(metrics) = pairs(&run["metrics"], " ", true) {
        lines.push(format!("Results:  {metrics}"));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pqc::keys::LEVEL_3;
    use std::collections::HashMap;

    fn run(id: &str, started: &str, finished: Option<&str>) -> Experiment {
        let at = |text: &str| {
            DateTime::parse_from_rfc3339(text)
                .unwrap()
                .with_timezone(&Utc)
        };
        Experiment {
            id: id.into(),
            name: "train".into(),
            status: if finished.is_some() {
                ExperimentStatus::Done
            } else {
                ExperimentStatus::Running
            },
            hyperparams: HashMap::from([("lr".to_string(), serde_json::json!(0.02))]),
            metrics: HashMap::from([("loss".to_string(), 0.25), ("broken".to_string(), f64::NAN)]),
            created_at: at(started),
            finished_at: finished.map(at),
            git_commit: Some("abc1234".into()),
            script: Some("train.py".into()),
            duration_secs: Some(12.5),
        }
    }

    fn context_in(folder: &Path) -> Context {
        Context {
            schema: 1,
            cwd: Some(std::fs::canonicalize(folder).unwrap().display().to_string()),
            script_path: None,
            script_sha256: Some("ab".repeat(32)),
            git_dirty: Some(true),
            ..Default::default()
        }
    }

    fn written_at(path: &Path, when: &str) {
        let time: SystemTime = DateTime::parse_from_rfc3339(when).unwrap().into();
        let file = std::fs::File::options().write(true).open(path).unwrap();
        file.set_modified(time).unwrap();
    }

    fn at(text: &str) -> DateTime<Utc> {
        DateTime::parse_from_rfc3339(text)
            .unwrap()
            .with_timezone(&Utc)
    }

    fn id_of(found: Found) -> String {
        match found {
            Found::One(exp, _) => exp.id.clone(),
            Found::None => "none".into(),
            Found::Several(count) => format!("{count} runs"),
        }
    }

    #[test]
    fn the_run_that_was_going_in_that_folder_is_found() {
        let tmp = tempfile::tempdir().unwrap();
        let project = tmp.path().join("project");
        let elsewhere = tmp.path().join("elsewhere");
        std::fs::create_dir_all(project.join("models")).unwrap();
        std::fs::create_dir_all(&elsewhere).unwrap();
        let checkpoint = project.join("models/starter.pt");
        std::fs::write(&checkpoint, b"weights").unwrap();
        written_at(&checkpoint, "2026-11-12T10:00:30Z");
        let now = at("2026-11-12T12:00:00Z");

        // Newest first, as the store lists them.
        let runs = vec![
            run(
                "exp-later",
                "2026-11-12T11:00:00Z",
                Some("2026-11-12T11:01:00Z"),
            ),
            run(
                "exp-other-folder",
                "2026-11-12T10:00:00Z",
                Some("2026-11-12T10:01:00Z"),
            ),
            run(
                "exp-the-one",
                "2026-11-12T10:00:00Z",
                Some("2026-11-12T10:01:00Z"),
            ),
            run(
                "exp-no-context",
                "2026-11-12T10:00:00Z",
                Some("2026-11-12T10:01:00Z"),
            ),
            run(
                "exp-earlier",
                "2026-11-12T09:00:00Z",
                Some("2026-11-12T09:01:00Z"),
            ),
        ];
        let context_of = |exp: &Experiment| match exp.id.as_str() {
            "exp-other-folder" => Some(context_in(&elsewhere)),
            "exp-no-context" => None,
            _ => Some(context_in(&project)),
        };
        let find = |path: &Path| id_of(find_run(path, &runs, context_of, |_| false, now));
        assert_eq!(find(&checkpoint), "exp-the-one");
        // A folder of checkpoints counts by its newest file.
        assert_eq!(find(&project.join("models")), "exp-the-one");

        // Written when no run was going: no run is named. That holds for
        // one second after a run ended as much as for half an hour.
        written_at(&checkpoint, "2026-11-12T10:30:00Z");
        assert_eq!(find(&checkpoint), "none");
        written_at(&checkpoint, "2026-11-12T10:01:01Z");
        assert_eq!(find(&checkpoint), "none");
        // Something that is not there.
        assert_eq!(find(&project.join("missing.pt")), "none");
    }

    #[test]
    fn one_run_right_after_another_does_not_take_its_checkpoint() {
        let tmp = tempfile::tempdir().unwrap();
        let checkpoint = tmp.path().join("m.pt");
        std::fs::write(&checkpoint, b"weights").unwrap();
        // Written at the end of the first run, one second before the
        // second one starts: within what a coarse clock could explain.
        written_at(&checkpoint, "2026-11-12T10:00:59Z");
        let runs = vec![
            run(
                "exp-second",
                "2026-11-12T10:01:00Z",
                Some("2026-11-12T10:02:00Z"),
            ),
            run(
                "exp-first",
                "2026-11-12T10:00:00Z",
                Some("2026-11-12T10:00:59Z"),
            ),
        ];
        let context_of = |_: &Experiment| Some(context_in(tmp.path()));
        let now = at("2026-11-12T12:00:00Z");
        assert_eq!(
            id_of(find_run(&checkpoint, &runs, context_of, |_| false, now)),
            "exp-first"
        );

        // With the first run not on record, the coarse clock is allowed
        // for: the second run is the only one that fits.
        assert_eq!(
            id_of(find_run(
                &checkpoint,
                &runs[..1],
                context_of,
                |_| false,
                now
            )),
            "exp-second"
        );
    }

    #[test]
    fn two_runs_going_at_once_in_one_folder_are_not_told_apart() {
        let tmp = tempfile::tempdir().unwrap();
        let checkpoint = tmp.path().join("m.pt");
        std::fs::write(&checkpoint, b"weights").unwrap();
        written_at(&checkpoint, "2026-11-12T10:00:30Z");
        let runs = vec![
            run(
                "exp-b",
                "2026-11-12T10:00:10Z",
                Some("2026-11-12T10:01:00Z"),
            ),
            run(
                "exp-a",
                "2026-11-12T10:00:00Z",
                Some("2026-11-12T10:01:00Z"),
            ),
        ];
        let context_of = |_: &Experiment| Some(context_in(tmp.path()));
        let now = at("2026-11-12T12:00:00Z");
        assert_eq!(
            id_of(find_run(&checkpoint, &runs, context_of, |_| false, now)),
            "2 runs"
        );
    }

    #[test]
    fn a_run_without_an_end_counts_only_while_it_is_alive() {
        let tmp = tempfile::tempdir().unwrap();
        let checkpoint = tmp.path().join("m.pt");
        std::fs::write(&checkpoint, b"weights").unwrap();
        written_at(&checkpoint, "2026-11-12T10:05:00Z");
        let now = at("2026-11-12T10:06:00Z");
        let runs = vec![run("exp-going", "2026-11-12T10:00:00Z", None)];
        let context_of = |_: &Experiment| Some(context_in(tmp.path()));
        assert_eq!(
            id_of(find_run(&checkpoint, &runs, context_of, |_| true, now)),
            "exp-going"
        );
        assert_eq!(
            id_of(find_run(&checkpoint, &runs, context_of, |_| false, now)),
            "none"
        );
    }

    #[test]
    fn the_statement_about_a_run_leaves_the_home_folder_out() {
        let tmp = tempfile::tempdir().unwrap();
        let mut exp = run(
            "exp-1",
            "2026-11-12T10:00:00Z",
            Some("2026-11-12T10:01:00Z"),
        );
        exp.script = Some(if cfg!(windows) {
            "C:\\Users\\someone\\project\\train.py".into()
        } else {
            "/home/someone/project/train.py".into()
        });
        let context = context_in(tmp.path());
        let origin = RunOrigin::of(&exp, tmp.path(), Some(&context), "found");
        assert_eq!(origin.script.as_deref(), Some("train.py"));
        assert_eq!(origin.state, "Done");
        assert_eq!(origin.started_at, "2026-11-12T10:00:00Z");
        assert_eq!(origin.script_sha256, context.script_sha256);
        assert_eq!(origin.git_dirty, Some(true));
        assert_eq!(
            origin.metrics.len(),
            1,
            "a value that is not a number is left out"
        );
        let text = serde_json::to_string(&origin).unwrap();
        assert!(!text.contains("someone"), "{text}");
        assert!(!text.contains(&tmp.path().display().to_string()), "{text}");

        exp.script = Some("scripts/train.py".into());
        assert_eq!(
            RunOrigin::of(&exp, tmp.path(), None, "named")
                .script
                .as_deref(),
            Some("scripts/train.py")
        );
    }

    fn saved_model(root: &Path) -> PathBuf {
        let folder = root.join("models").join("starter").join("v1");
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("starter.pt"), b"weights").unwrap();
        folder
    }

    fn origin() -> Origin {
        let exp = run(
            "exp-1",
            "2026-11-12T10:00:00Z",
            Some("2026-11-12T10:01:00Z"),
        );
        Origin {
            tool: "zernel 0.1.0".into(),
            model: "starter:v1".into(),
            saved_at: "2026-11-12T10:02:00Z".into(),
            run: Some(RunOrigin::of(&exp, Path::new("/nowhere"), None, "found")),
        }
    }

    #[test]
    fn an_unsigned_model_says_so_and_shows_the_note() {
        let tmp = tempfile::tempdir().unwrap();
        let folder = saved_model(tmp.path());
        let store = Store::at(tmp.path().join("keys"));
        let noted = origin();
        let report =
            check_model("starter:v1", &folder, Some(&noted), &store, None, |_| true).unwrap();
        assert_eq!(report.state, "unsigned");
        assert!(!report.origin_signed);
        assert_eq!(report.origin.as_ref().unwrap()["run"]["id"], "exp-1");
        assert_eq!(report.run_known_here, Some(true));
        assert!(report.signature.is_none());
        assert!(!report.is_valid());

        // A model whose folder is gone is an error, not a finding.
        assert!(
            check_model("x:y", &tmp.path().join("gone"), None, &store, None, |_| {
                true
            })
            .is_err()
        );
    }

    #[test]
    fn a_signed_model_is_checked_with_its_origin() {
        if !ossl::post_quantum_available() {
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let folder = saved_model(tmp.path());
        let store = Store::at(tmp.path().join("keys"));
        store
            .save("default", &PrivateKeys::generate(LEVEL_3).unwrap(), false)
            .unwrap();
        let noted = origin();
        let private = store.load_private("default").unwrap();
        let (_, files) = sign_model(&folder, Some(&noted), &private, false, None).unwrap();
        assert_eq!(files, 1);

        let known = known_keys(&store);
        let note = signature_note(&folder, &known).unwrap();
        assert_eq!(note.key_name.as_deref(), Some("default"));
        assert!(note.own_key);
        assert_eq!(note.algorithm, "ML-DSA-65");

        let report = check_model("starter:v1", &folder, None, &store, None, |id| {
            id == "exp-1"
        })
        .unwrap();
        assert_eq!(report.state, "valid", "{}", report.message);
        assert!(report.is_valid());
        assert!(report.origin_signed);
        assert_eq!(
            report.origin.as_ref().unwrap()["run"]["metrics"]["loss"],
            0.25
        );
        assert_eq!(report.run_known_here, Some(true));
        let signature = report.signature.unwrap();
        assert_eq!(signature.key_name.as_deref(), Some("default"));
        assert_eq!(signature.files, Some(1));
        assert!(report.message.contains("key 'default'"));

        // The same, against the public key file of the signer.
        let public = store.public_path("default");
        let report = check_model("starter:v1", &folder, None, &store, Some(&public), |_| {
            false
        })
        .unwrap();
        assert_eq!(report.state, "valid");
        assert_eq!(report.run_known_here, Some(false));

        // A file changed after signing.
        std::fs::write(folder.join("starter.pt"), b"other weights").unwrap();
        let report = check_model("starter:v1", &folder, None, &store, None, |_| true).unwrap();
        assert_eq!(report.state, "changed");
        assert_eq!(report.problems, ["changed: starter.pt"]);
        assert!(
            report.origin_signed,
            "the origin that was signed is still shown"
        );
        assert!(report.message.contains("NOT"));
        std::fs::write(folder.join("starter.pt"), b"weights").unwrap();

        // A key store that does not hold the signer's key.
        let strangers = Store::at(tmp.path().join("other-keys"));
        let report = check_model(
            "starter:v1",
            &folder,
            Some(&noted),
            &strangers,
            None,
            |_| true,
        )
        .unwrap();
        assert_eq!(report.state, "unknown_signer");
        assert!(
            !report.origin_signed,
            "an origin nobody vouches for is not passed off as signed"
        );
        assert!(report.signature.unwrap().key_name.is_none());

        // A signature file that is not one.
        std::fs::write(sign::signature_path(&folder), "{}").unwrap();
        let report = check_model("starter:v1", &folder, None, &store, None, |_| true).unwrap();
        assert_eq!(report.state, "invalid");
        assert!(report.origin.is_none());
    }

    #[test]
    fn another_keys_signature_is_replaced_only_when_asked() {
        if !ossl::post_quantum_available() {
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let folder = saved_model(tmp.path());
        let first = PrivateKeys::generate(LEVEL_3).unwrap();
        let second = PrivateKeys::generate(LEVEL_3).unwrap();
        sign_model(&folder, None, &first, false, None).unwrap();
        // The same key signs again without being asked twice.
        sign_model(&folder, None, &first, false, None).unwrap();
        let error = sign_model(&folder, None, &second, false, None)
            .unwrap_err()
            .to_string();
        assert!(error.contains("another key"), "{error}");
        sign_model(&folder, None, &second, true, None).unwrap();
        assert_eq!(
            sign::named_in(&folder).unwrap().0,
            second.public().unwrap().sign_id().unwrap()
        );
    }

    #[test]
    fn a_save_signs_with_the_default_key_where_there_is_one() {
        let tmp = tempfile::tempdir().unwrap();
        let store = Store::at(tmp.path().join("keys"));
        assert!(matches!(
            signing_for(&store, None, true).unwrap(),
            Signing::Without(why) if why.contains("--no-sign")
        ));
        if !ossl::post_quantum_available() {
            return;
        }
        assert!(matches!(
            signing_for(&store, None, false).unwrap(),
            Signing::Without(why) if why.contains("zernel pqc keygen")
        ));
        // A key asked for by name must be there.
        assert!(signing_for(&store, Some("release"), false).is_err());
        store
            .save("default", &PrivateKeys::generate(LEVEL_3).unwrap(), false)
            .unwrap();
        assert!(matches!(
            signing_for(&store, None, false).unwrap(),
            Signing::With(name, _) if name == "default"
        ));
    }

    #[test]
    fn the_origin_is_printed_in_plain_lines() {
        let value = serde_json::to_value(origin()).unwrap();
        let lines = origin_lines(&value, Some(true));
        let text = lines.join("\n");
        assert!(
            text.contains("Run:      exp-1 (train), Done, in the records of this machine"),
            "{text}"
        );
        assert!(
            text.contains("last written in the folder of this run"),
            "{text}"
        );
        assert!(text.contains("Script:   train.py"), "{text}");
        assert!(text.contains("Commit:   abc1234"), "{text}");
        assert!(text.contains("Settings: lr=0.02"), "{text}");
        assert!(text.contains("Results:  loss 0.2500"), "{text}");
        let counted =
            serde_json::json!({"run": {"id": "exp-1", "metrics": {"epoch": 30.0, "loss": 0.5}}});
        let text = origin_lines(&counted, None).join(
            "
",
        );
        assert!(text.contains("Results:  epoch 30, loss 0.5000"), "{text}");

        let none = serde_json::json!({"tool": "zernel 0.1.0", "model": "a:b", "saved_at": "2026-11-12T10:02:00Z"});
        let text = origin_lines(&none, None).join("\n");
        assert!(text.contains("none on record"), "{text}");
    }
}
