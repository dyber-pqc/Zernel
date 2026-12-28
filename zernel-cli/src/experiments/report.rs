// Copyright (C) 2026 Dyber, Inc. — Proprietary

//! What `zernel exp list --json` and `zernel exp show --json` print.
//!
//! Other programs read these, the ML Studio editor extension first among
//! them, so the shape is a contract: `schema` goes up when a field is
//! removed or changes meaning. Adding a field does not change it.

use super::series::{self, Point};
use super::store::{Experiment, ExperimentStatus};
use super::{context, notes, outputs, process, usage};
use crate::remote::kex;
use crate::remote::run as remote_run;
use chrono::{DateTime, Utc};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::Path;

pub const SCHEMA: u32 = 1;

/// Points of history `exp show --json` gives unless asked for another number.
pub const DEFAULT_POINTS: usize = 2000;
/// Lines from the end of the log that `exp show --json` gives.
const TAIL_LINES: usize = 40;
/// How far back from the end of the log those lines are looked for.
const TAIL_BYTES: u64 = 64 * 1024;
/// Characters of one of those lines.
const TAIL_LINE_CHARS: usize = 400;

/// Where a run stands. Unlike the status in the record, this accounts for a
/// run whose process is gone without having finished its record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum State {
    Running,
    Done,
    Failed,
    Interrupted,
    Queued,
    /// A run on a machine whose follower here is gone. It may well go on
    /// there: `zernel run --attach` finds out.
    Unfollowed,
}

impl State {
    /// `running` says whether the process of the run is still there.
    pub fn of(status: &ExperimentStatus, running: bool) -> Self {
        match status {
            ExperimentStatus::Running if running => State::Running,
            ExperimentStatus::Running | ExperimentStatus::Interrupted => State::Interrupted,
            ExperimentStatus::Done => State::Done,
            ExperimentStatus::Failed => State::Failed,
            ExperimentStatus::Queued => State::Queued,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            State::Running => "Running",
            State::Done => "Done",
            State::Failed => "Failed",
            State::Interrupted => "Interrupted",
            State::Queued => "Queued",
            State::Unfollowed => "Not followed",
        }
    }
}

impl std::fmt::Display for State {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.pad(self.label())
    }
}

/// The state of a run whose folder is `dir`.
pub fn state(exp: &Experiment, dir: &Path) -> State {
    let running = exp.status == ExperimentStatus::Running && process::alive(dir);
    if exp.status == ExperimentStatus::Running
        && !running
        && dir.join(remote_run::FILE_NAME).is_file()
    {
        return State::Unfollowed;
    }
    State::of(&exp.status, running)
}

/// The machine a run ran on.
#[derive(Debug, Serialize)]
pub struct RunMachine {
    /// Its name in ~/.ssh/config.
    pub name: String,
    pub address: String,
    /// The copy of the folder there, which the run's files are in.
    pub folder: String,
    /// The key exchange of the connection the run started over.
    pub kex: Option<String>,
    pub kex_label: Option<String>,
    pub post_quantum: Option<bool>,
}

impl RunMachine {
    pub fn read(dir: &Path) -> Option<Self> {
        let remote = remote_run::read(dir)?;
        Some(Self {
            kex_label: remote.kex.as_deref().map(kex::describe),
            post_quantum: remote.kex.as_deref().map(kex::post_quantum),
            kex: remote.kex,
            name: remote.machine,
            address: remote.address,
            folder: remote.folder,
        })
    }
}

#[derive(Debug, Serialize)]
pub struct Run {
    pub id: String,
    pub name: String,
    pub state: State,
    pub script: Option<String>,
    pub git_commit: Option<String>,
    pub created_at: DateTime<Utc>,
    pub finished_at: Option<DateTime<Utc>>,
    pub duration_secs: Option<f64>,
    /// The latest value of each metric.
    pub metrics: BTreeMap<String, f64>,
    /// The named arguments the script was started with.
    pub hyperparams: BTreeMap<String, serde_json::Value>,
    /// What its owner wrote about the run, if anything.
    pub note: Option<String>,
    /// The tags its owner gave it.
    pub tags: Vec<String>,
    /// What the run used of the machine, in means and peaks. Nothing for
    /// a run that was not looked at: see `usage`.
    pub usage: Option<usage::Summary>,
    /// The machine it ran on, for a run that ran on one over SSH.
    pub machine: Option<RunMachine>,
}

impl Run {
    pub fn new(exp: &Experiment, dir: &Path) -> Self {
        let said = notes::read(dir);
        Self {
            machine: RunMachine::read(dir),
            note: said.note,
            tags: said.tags,
            usage: usage::read_summary(dir),
            id: exp.id.clone(),
            name: exp.name.clone(),
            state: state(exp, dir),
            script: exp.script.clone(),
            git_commit: exp.git_commit.clone(),
            created_at: exp.created_at,
            finished_at: exp.finished_at,
            duration_secs: exp.duration_secs,
            metrics: exp
                .metrics
                .iter()
                .filter(|(_, v)| v.is_finite())
                .map(|(k, v)| (k.clone(), *v))
                .collect(),
            hyperparams: exp
                .hyperparams
                .iter()
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct ListReport {
    pub schema: u32,
    pub runs: Vec<Run>,
}

#[derive(Debug, Serialize)]
pub struct ShowReport {
    pub schema: u32,
    pub run: Run,
    /// The file holding what the script printed, when there is one.
    pub log_path: Option<String>,
    /// The last lines of that file. For a run that failed, this is where
    /// the reason usually is.
    pub log_tail: Vec<String>,
    /// Readings in the history of the run, before thinning.
    pub series_total: usize,
    /// The history, thinned to the number of points asked for.
    pub series: Vec<Point>,
    /// The folder the run was started in, where it was noted.
    pub cwd: Option<String>,
    /// SHA-256 of the script as it was when the run started.
    pub script_sha256: Option<String>,
    /// What scheduled the CPUs for the run: "zernel" (Zernel's policy, in
    /// a scope of its own) or "kernel". Nothing for older runs.
    pub cpu_scheduler: Option<String>,
    /// The files the run wrote, where the list was made: see `outputs`.
    pub outputs: Option<outputs::Outputs>,
    /// What the run used of the machine over time, thinned as `series` is.
    pub usage_series: Vec<usage::Sample>,
}

impl ShowReport {
    pub fn new(exp: &Experiment, dir: &Path, max_points: usize) -> Self {
        let log = dir.join("output.log");
        let history = series::read(dir);
        let context = context::read(dir);
        // The files of a run on a machine stay there. Which of them have a
        // copy in the folder here is looked up each time.
        let folder = context.as_ref().and_then(|c| c.folder());
        let outputs = outputs::read(dir).map(|mut listed| {
            if listed.machine.is_some() {
                for file in &mut listed.files {
                    file.here = Some(
                        folder
                            .as_ref()
                            .is_some_and(|folder| folder.join(&file.path).is_file()),
                    );
                }
            }
            listed
        });
        Self {
            cwd: context.as_ref().and_then(|c| c.cwd.clone()),
            script_sha256: context.as_ref().and_then(|c| c.script_sha256.clone()),
            cpu_scheduler: context.and_then(|c| c.cpu_scheduler),
            outputs,
            usage_series: usage::thin(usage::read(dir), max_points),
            schema: SCHEMA,
            run: Run::new(exp, dir),
            log_path: log.exists().then(|| log.display().to_string()),
            log_tail: tail(&log),
            series_total: history.len(),
            series: series::thin(history, max_points),
        }
    }
}

/// The last lines of a file, without reading the whole of a long one.
pub(crate) fn tail(path: &Path) -> Vec<String> {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut file) = std::fs::File::open(path) else {
        return Vec::new();
    };
    let size = file.metadata().map(|m| m.len()).unwrap_or(0);
    let from = size.saturating_sub(TAIL_BYTES);
    let mut bytes = Vec::new();
    if file.seek(SeekFrom::Start(from)).is_err() || file.read_to_end(&mut bytes).is_err() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&bytes);
    let mut lines: Vec<&str> = text.lines().collect();
    // Starting in the middle of the file starts in the middle of a line.
    if from > 0 && !lines.is_empty() {
        lines.remove(0);
    }
    let skip = lines.len().saturating_sub(TAIL_LINES);
    lines[skip..]
        .iter()
        .map(|line| line.chars().take(TAIL_LINE_CHARS).collect())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn the_end_of_a_log_is_given_whatever_its_length() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("output.log");
        assert!(tail(&path).is_empty());

        std::fs::write(&path, "one\ntwo\nthree\n").unwrap();
        assert_eq!(tail(&path), ["one", "two", "three"]);

        let long: String = (0..20_000).map(|i| format!("line {i}\n")).collect();
        std::fs::write(&path, long).unwrap();
        let lines = tail(&path);
        assert_eq!(lines.len(), TAIL_LINES);
        assert_eq!(lines.last().unwrap(), "line 19999");
        assert_eq!(lines[0], format!("line {}", 20_000 - TAIL_LINES));

        std::fs::write(&path, "x".repeat(TAIL_LINE_CHARS * 3)).unwrap();
        assert_eq!(tail(&path)[0].chars().count(), TAIL_LINE_CHARS);
    }

    fn experiment(status: ExperimentStatus) -> Experiment {
        Experiment {
            id: "exp-20261110-120000-abcd1234".into(),
            name: "train".into(),
            status,
            hyperparams: HashMap::from([("lr".into(), serde_json::json!(0.001))]),
            metrics: HashMap::from([("loss".into(), 0.25), ("bad".into(), f64::NAN)]),
            created_at: Utc::now(),
            finished_at: None,
            git_commit: Some("abc1234".into()),
            script: Some("train.py".into()),
            duration_secs: None,
        }
    }

    #[test]
    fn a_running_record_with_a_live_process_is_running() {
        let dir = tempfile::tempdir().unwrap();
        process::mark(dir.path()).unwrap();
        let exp = experiment(ExperimentStatus::Running);
        assert_eq!(state(&exp, dir.path()), State::Running);
    }

    #[test]
    fn a_running_record_whose_process_is_gone_is_interrupted() {
        let dir = tempfile::tempdir().unwrap();
        let exp = experiment(ExperimentStatus::Running);
        assert_eq!(state(&exp, dir.path()), State::Interrupted);
    }

    #[test]
    fn a_finished_record_keeps_its_status_whatever_the_marker_says() {
        let dir = tempfile::tempdir().unwrap();
        process::mark(dir.path()).unwrap();
        assert_eq!(
            state(&experiment(ExperimentStatus::Done), dir.path()),
            State::Done
        );
        assert_eq!(
            state(&experiment(ExperimentStatus::Failed), dir.path()),
            State::Failed
        );
        assert_eq!(
            state(&experiment(ExperimentStatus::Interrupted), dir.path()),
            State::Interrupted
        );
    }

    #[test]
    fn the_list_is_json_other_programs_can_rely_on() {
        let dir = tempfile::tempdir().unwrap();
        let report = ListReport {
            schema: SCHEMA,
            runs: vec![Run::new(&experiment(ExperimentStatus::Done), dir.path())],
        };
        let json: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&report).unwrap()).unwrap();
        assert_eq!(json["schema"], 1);
        let run = &json["runs"][0];
        assert_eq!(run["id"], "exp-20261110-120000-abcd1234");
        assert_eq!(run["state"], "done");
        assert_eq!(run["metrics"]["loss"], 0.25);
        assert_eq!(run["hyperparams"]["lr"], 0.001);
        assert_eq!(run["script"], "train.py");
        // JSON has no NaN: a value that is not a number is left out.
        assert!(run["metrics"].get("bad").is_none());
    }

    #[test]
    fn the_detail_carries_the_history_and_the_log() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("output.log"), "loss: 0.5\n").unwrap();
        let mut writer = series::Writer::create(dir.path()).unwrap();
        for i in 0..50 {
            writer
                .append(
                    i as f64,
                    &HashMap::from([("loss".to_string(), 1.0 / (i as f64 + 1.0))]),
                )
                .unwrap();
        }

        let report = ShowReport::new(&experiment(ExperimentStatus::Done), dir.path(), 10);
        assert_eq!(report.series_total, 50);
        assert_eq!(report.series.len(), 10);
        assert!(report.log_path.unwrap().ends_with("output.log"));

        let json: serde_json::Value = serde_json::from_str(
            &serde_json::to_string(&ShowReport::new(
                &experiment(ExperimentStatus::Done),
                dir.path(),
                10,
            ))
            .unwrap(),
        )
        .unwrap();
        assert_eq!(json["series"][0]["t"], 0.0);
        assert_eq!(json["series"][0]["values"]["loss"], 1.0);
    }

    #[test]
    fn a_run_without_a_log_says_so() {
        let dir = tempfile::tempdir().unwrap();
        let report = ShowReport::new(&experiment(ExperimentStatus::Done), dir.path(), 10);
        assert!(report.log_path.is_none());
        assert!(report.series.is_empty());
    }
}
