// Copyright (C) 2026 Dyber, Inc. — Proprietary

//! The tools `zernel mcp` offers: what this machine has recorded of
//! training runs, saved models and data files, given as text a language
//! model can read.
//!
//! Every tool only reads. None changes, deletes, signs or runs anything,
//! so a model that is wrong, or is told something false by a log line or a
//! data file it reads, can mislead but cannot act. What is given is bounded:
//! a model with a small context must not be handed a whole history.

use crate::commands::exp::format_duration;
use crate::commands::model;
use crate::datasets::{profile, rows};
use crate::experiments::report::{self, Run};
use crate::experiments::series::{self, Point};
use crate::experiments::store::{Experiment, ExperimentStore};
use crate::experiments::{context, outputs, tracker, usage};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// The most text one answer holds. More is cut, and the cut is said.
pub const MAX_TEXT: usize = 12_000;
/// Runs one list gives at most.
const MAX_RUNS: usize = 100;
/// Readings of one metric `get_metric_history` gives at most.
const MAX_POINTS: usize = 200;
/// Readings that show how a metric went, in the summary of a run.
const SHAPE_POINTS: usize = 12;
/// Metrics described in the summary of a run.
const MAX_METRICS: usize = 16;
/// Lines from the end of the log of a run.
const LOG_LINES: usize = 25;
/// Files written by a run that are named.
const FILES_SHOWN: usize = 10;
/// Rows of a data file one answer gives at most.
const MAX_ROWS: usize = 50;
/// Data files listed at most, and how deep in a folder they are looked for.
const DATASETS_SHOWN: usize = 200;
const DATASETS_DEPTH: usize = 6;
/// Entries looked at when listing data files, so that a home folder given
/// as a root is not walked for minutes.
const DATASETS_LOOKED_AT: usize = 50_000;
/// What data files end in.
const DATA_ENDINGS: [&str; 6] = ["csv", "tsv", "tab", "jsonl", "ndjson", "parquet"];
/// Folders that hold no data of the user's own.
const SKIPPED_FOLDERS: [&str; 6] = [
    "node_modules",
    "__pycache__",
    "site-packages",
    "venv",
    "env",
    "ml-env",
];

const NO_RUNS: &str =
    "No runs are recorded on this machine yet. A run is recorded when a script is started with `zernel run <script>`, or with Run as Experiment in ML Studio.";

/// Where the records are, and which folders data files may be read in.
pub struct Places {
    /// The database of runs.
    pub runs_db: PathBuf,
    /// The folder that holds a folder for each run.
    pub runs_dir: PathBuf,
    /// Folders data files are listed and read in, as full paths.
    pub roots: Vec<PathBuf>,
}

impl Places {
    /// The records of the user running this, and the given folders.
    pub fn of_this_user(roots: Vec<PathBuf>) -> Self {
        let runs_dir = tracker::zernel_dir().join("experiments");
        Self {
            runs_db: runs_dir.join("experiments.db"),
            runs_dir,
            roots,
        }
    }
}

/// The tools, over the records in `places`.
pub struct Tools {
    places: Places,
}

/// What a tool gives back: text for the model, or what went wrong, also in
/// words for the model, so that it can try again differently.
pub type Answer = Result<String, String>;

impl Tools {
    pub fn new(places: Places) -> Self {
        Self { places }
    }

    /// The tools as `tools/list` describes them.
    pub fn definitions(&self) -> Vec<Value> {
        let run_id = json!({
            "type": "string",
            "description": "The id of a run, as list_runs gives it, for example exp-20261116-101500-ab12cd34. Its last part alone (ab12cd34) is enough."
        });
        let path = json!({
            "type": "string",
            "description": "The data file, as list_datasets gives it: a path inside one of the folders this server reads."
        });
        vec![
            tool(
                "list_runs",
                "List runs",
                "List the training runs recorded on this machine, newest first, or ordered by a result or setting: id, name, state, when, how long, settings and last results. To find the run with the lowest loss, order by loss.",
                json!({
                    "limit": {"type": "integer", "minimum": 1, "maximum": MAX_RUNS, "default": 20, "description": "How many runs, at most."},
                    "tag": {"type": "string", "description": "Only runs with this tag."},
                    "state": {"type": "string", "enum": ["running", "done", "failed", "interrupted", "queued"], "description": "Only runs in this state."},
                    "order_by": {"type": "string", "description": "A result or setting to order by, for example loss, accuracy or lr. Lowest first."},
                    "highest_first": {"type": "boolean", "default": false, "description": "With order_by: highest first instead."}
                }),
                &[],
            ),
            tool(
                "get_run",
                "Look at a run",
                "Everything recorded about one run: its script, settings and last results, how each metric changed over the run and when one stopped being a number, what it used of the machine, the files it wrote, its note and tags, and the last lines of its log.",
                json!({"run_id": run_id}),
                &["run_id"],
            ),
            tool(
                "get_metric_history",
                "Metric history",
                "The readings of one metric of a run over time, in seconds from its start, thinned to evenly spaced readings that keep the first and the last.",
                json!({
                    "run_id": run_id,
                    "metric": {"type": "string", "description": "The name of the metric, for example loss."},
                    "points": {"type": "integer", "minimum": 2, "maximum": MAX_POINTS, "default": 50, "description": "How many readings, at most."}
                }),
                &["run_id", "metric"],
            ),
            tool(
                "compare_runs",
                "Compare runs",
                "Compare 2 to 8 runs: the settings that differ between them, the settings they share, and their last results side by side.",
                json!({
                    "run_ids": {"type": "array", "items": run_id, "minItems": 2, "maxItems": 8, "description": "The runs to compare."}
                }),
                &["run_ids"],
            ),
            tool(
                "list_models",
                "List saved models",
                "The models saved on this machine with zernel model save: name and tag, when, size, the run that made each, and the key its signature names. Signatures are not checked here: check_model checks one.",
                json!({}),
                &[],
            ),
            tool(
                "check_model",
                "Check a model",
                "Check the ML-DSA signature of a saved model and whether its files changed since it was signed, and give where it came from: the run, its script and settings.",
                json!({
                    "model": {"type": "string", "description": "The model as name:tag, for example classifier:v2. Without a tag, latest."}
                }),
                &["model"],
            ),
            tool(
                "list_datasets",
                "List data files",
                "The data files (.csv, .tsv, .jsonl, .ndjson, .parquet) in the folders this server reads, with their sizes.",
                json!({}),
                &[],
            ),
            tool(
                "summarise_dataset",
                "Summarise a data file",
                "Read a data file from start to end and summarise it: its rows and columns, the kind of each column, missing values, rows that are copies of others, the column that looks like the labels, and how often each value appears where there are few.",
                json!({"path": path}),
                &["path"],
            ),
            tool(
                "get_dataset_rows",
                "Rows of a data file",
                "Rows of a data file as they are in it, from a given row on.",
                json!({
                    "path": path,
                    "from": {"type": "integer", "minimum": 0, "default": 0, "description": "The first row to give, counted from 0."},
                    "count": {"type": "integer", "minimum": 1, "maximum": MAX_ROWS, "default": 20, "description": "How many rows, at most."}
                }),
                &["path"],
            ),
        ]
    }

    /// Calls the tool `name`. Nothing when there is no such tool.
    pub fn call(&self, name: &str, args: &Map<String, Value>) -> Option<Answer> {
        let answer = match name {
            "list_runs" => self.list_runs(args),
            "get_run" => self.get_run(args),
            "get_metric_history" => self.get_metric_history(args),
            "compare_runs" => self.compare_runs(args),
            "list_models" => Ok(model::list_in_words()),
            "check_model" => need_text(args, "model")
                .and_then(|m| model::check_in_words(m.trim()).map_err(|e| sentence(&e))),
            "list_datasets" => self.list_datasets(),
            "summarise_dataset" => self.summarise_dataset(args),
            "get_dataset_rows" => self.get_dataset_rows(args),
            _ => return None,
        };
        Some(answer.map(|text| bounded(&text)))
    }

    // --- Runs ---------------------------------------------------------------

    /// The store of runs, or nothing when no run was ever recorded. It is
    /// not made here: this only reads.
    fn store(&self) -> Result<Option<ExperimentStore>, String> {
        if !self.places.runs_db.exists() {
            return Ok(None);
        }
        ExperimentStore::open(&self.places.runs_db)
            .map(Some)
            .map_err(|e| format!("The records of runs could not be read: {e}"))
    }

    fn all_runs(&self) -> Result<Vec<Experiment>, String> {
        match self.store()? {
            None => Ok(Vec::new()),
            Some(store) => store
                .list(usize::MAX >> 1)
                .map_err(|e| format!("The records of runs could not be read: {e}")),
        }
    }

    /// The run `given` names: its whole id, or a part of it that only one
    /// run's id holds (small models shorten ids).
    fn run_of(&self, given: &str) -> Result<(Experiment, PathBuf), String> {
        let given = given.trim();
        let shape_ok = given.len() >= 4
            && given.len() <= 64
            && given.chars().all(|c| c.is_ascii_alphanumeric() || c == '-');
        if !shape_ok {
            return Err(format!(
                "\"{given}\" is not the id of a run. Ids look like exp-20261116-101500-ab12cd34, and list_runs gives them."
            ));
        }
        let Some(store) = self.store()? else {
            return Err(NO_RUNS.into());
        };
        let found = if tracker::is_experiment_id(given) {
            store
                .get(given)
                .map_err(|e| format!("The records of runs could not be read: {e}"))?
        } else {
            None
        };
        let exp = match found {
            Some(exp) => exp,
            None => {
                let all = store
                    .list(usize::MAX >> 1)
                    .map_err(|e| format!("The records of runs could not be read: {e}"))?;
                let mut fitting: Vec<Experiment> =
                    all.into_iter().filter(|e| e.id.contains(given)).collect();
                match fitting.len() {
                    1 => fitting.remove(0),
                    0 => {
                        return Err(format!(
                            "There is no run {given}. list_runs gives the runs there are."
                        ))
                    }
                    n => {
                        return Err(format!(
                            "{n} runs have \"{given}\" in their id. Give the whole id: list_runs gives them."
                        ))
                    }
                }
            }
        };
        if !tracker::is_experiment_id(&exp.id) {
            return Err(format!("The run {} has an id this does not read.", exp.id));
        }
        let dir = self.places.runs_dir.join(&exp.id);
        Ok((exp, dir))
    }

    fn list_runs(&self, args: &Map<String, Value>) -> Answer {
        let limit = int_arg(args, "limit", 20, 1, MAX_RUNS)?;
        let tag = text_arg(args, "tag")?.map(|t| t.trim().to_string());
        let wanted_state = text_arg(args, "state")?.map(|s| s.trim().to_lowercase());
        if let Some(state) = &wanted_state {
            if !["running", "done", "failed", "interrupted", "queued"].contains(&state.as_str()) {
                return Err(format!(
                    "\"{state}\" is not a state. A run is running, done, failed, interrupted or queued."
                ));
            }
        }
        let order_by = text_arg(args, "order_by")?.map(|o| o.trim().to_string());
        let highest_first = match args.get("highest_first") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(Value::String(s)) if s == "true" || s == "false" => s == "true",
            Some(_) => return Err("highest_first is true or false.".into()),
        };
        let all = self.all_runs()?;
        if all.is_empty() {
            return Ok(NO_RUNS.into());
        }
        let mut fitting = Vec::new();
        for exp in &all {
            let run = Run::new(exp, &self.places.runs_dir.join(&exp.id));
            if let Some(tag) = &tag {
                if !run.tags.contains(tag) {
                    continue;
                }
            }
            if let Some(state) = &wanted_state {
                if run.state.label().to_lowercase() != *state {
                    continue;
                }
            }
            fitting.push(run);
        }
        let mut what = String::new();
        if let Some(tag) = &tag {
            what.push_str(&format!(" with the tag {tag}"));
        }
        if let Some(state) = &wanted_state {
            what.push_str(&format!(" that are {state}"));
        }
        if fitting.is_empty() {
            return Ok(format!(
                "No runs{what}. {} run{} recorded in all.",
                all.len(),
                if all.len() == 1 { " is" } else { "s are" }
            ));
        }
        // Ordered by a result or a setting when asked. A run without that
        // value comes last: having none is not being lowest.
        let mut order = "newest first".to_string();
        if let Some(key) = &order_by {
            let value = |run: &Run| -> Option<f64> {
                run.metrics
                    .get(key)
                    .copied()
                    .or_else(|| run.hyperparams.get(key).and_then(Value::as_f64))
            };
            if !fitting.iter().any(|run| value(run).is_some()) {
                return Err(format!(
                    "None of these runs has a number named {key}. list_runs without order_by shows the results and settings they have."
                ));
            }
            fitting.sort_by(|a, b| match (value(a), value(b)) {
                (Some(x), Some(y)) if highest_first => y.total_cmp(&x),
                (Some(x), Some(y)) => x.total_cmp(&y),
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (None, None) => std::cmp::Ordering::Equal,
            });
            let without = fitting.iter().filter(|run| value(run).is_none()).count();
            order = format!(
                "ordered by {key}, {} first",
                if highest_first { "highest" } else { "lowest" }
            );
            if without > 0 {
                order.push_str(&format!("; {without} without {key} at the end"));
            }
        }
        let total = fitting.len();
        fitting.truncate(limit);
        let mut out = if total > fitting.len() {
            format!(
                "{} of {total} runs{what}, {order}. Ask with a larger limit for more.\n",
                fitting.len()
            )
        } else {
            format!(
                "{total} run{}{what}, {order}.\n",
                if total == 1 { "" } else { "s" }
            )
        };
        for run in &fitting {
            let ended = ended_not_numbers(&self.places.runs_dir.join(&run.id));
            out.push_str(&format!("- {}\n", run_line(run, &ended)));
        }
        Ok(out)
    }

    fn get_run(&self, args: &Map<String, Value>) -> Answer {
        let (exp, dir) = self.run_of(&need_text(args, "run_id")?)?;
        let run = Run::new(&exp, &dir);
        let history = series::read(&dir);
        let mut out = format!(
            "Run {} \"{}\": {}.\n",
            run.id,
            run.name,
            run.state.label().to_lowercase()
        );

        let ctx = context::read(&dir);
        let mut script = format!("Script: {}", run.script.as_deref().unwrap_or("not known"));
        if let Some(cwd) = ctx.as_ref().and_then(|c| c.cwd.as_deref()) {
            script.push_str(&format!(", started in {cwd}"));
        }
        script.push('.');
        if let Some(sha) = ctx.as_ref().and_then(|c| c.script_sha256.as_deref()) {
            script.push_str(&format!(" SHA-256 of the script then: {sha}."));
        }
        if let Some(commit) = &run.git_commit {
            script.push_str(&format!(" Git commit {commit}"));
            match ctx.as_ref().and_then(|c| c.git_dirty) {
                Some(true) => script.push_str(", with changes that were not committed."),
                Some(false) => script.push_str(", with no changes besides."),
                None => script.push('.'),
            }
        }
        out.push_str(&script);
        out.push('\n');

        let mut when = format!("Started {}", run.created_at.format("%Y-%m-%d %H:%M:%S UTC"));
        if let Some(finished) = run.finished_at {
            when.push_str(&format!(
                ", ended {}",
                finished.format("%Y-%m-%d %H:%M:%S UTC")
            ));
        }
        if let Some(secs) = run.duration_secs {
            when.push_str(&format!(", after {}", format_duration(secs)));
        }
        out.push_str(&when);
        out.push_str(".\n");

        out.push_str(&format!("Settings: {}\n", settings_text(&run.hyperparams)));

        let tracks = tracks(&history);
        let ended_not_numbers: Vec<&str> = tracks
            .iter()
            .filter(|(_, track)| matches!(track.last(), Some((_, None))))
            .map(|(name, _)| name.as_str())
            .collect();
        let mut results = Vec::new();
        if !run.metrics.is_empty() {
            results.push(results_text(&run.metrics));
        }
        for name in &ended_not_numbers {
            results.push(format!(
                "{name} has none, as its last reading was not a number"
            ));
        }
        if results.is_empty() {
            results.push("none".into());
        }
        out.push_str(&format!("Last results: {}\n", results.join("; ")));

        if !run.tags.is_empty() {
            out.push_str(&format!("Tags: {}\n", run.tags.join(", ")));
        }
        if let Some(note) = &run.note {
            out.push_str(&format!("Note by its owner: {note}\n"));
        }

        let worth = worth_a_look(run.state, &tracks);
        if !worth.is_empty() {
            out.push_str("\nWorth a look:\n");
            for line in &worth {
                out.push_str(&format!("- {line}\n"));
            }
        }

        out.push('\n');
        if tracks.is_empty() {
            out.push_str("No metric was read from what the script printed.\n");
        } else {
            out.push_str(&format!(
                "How each metric went ({} readings in all; times in seconds from the start):\n",
                history.len()
            ));
            for (name, track) in ordered(&tracks).into_iter().take(MAX_METRICS) {
                out.push_str(&format!("- {}\n", track_text(name, track)));
            }
            if tracks.len() > MAX_METRICS {
                out.push_str(&format!(
                    "And {} more metrics. get_metric_history gives any of them.\n",
                    tracks.len() - MAX_METRICS
                ));
            }
        }

        out.push('\n');
        match usage::read_summary(&dir) {
            Some(used) => out.push_str(&format!(
                "What it used of the machine: {}, from {} look{} while it ran.\n",
                used.in_words(),
                used.samples,
                if used.samples == 1 { "" } else { "s" }
            )),
            None => out.push_str("What it used of the machine was not recorded.\n"),
        }
        if let Some(written) = outputs::read(&dir) {
            if written.files.is_empty() {
                out.push_str("It wrote no files in the folder it was started in.\n");
            } else {
                out.push_str("Files it wrote in the folder it was started in:\n");
                for file in written.files.iter().take(FILES_SHOWN) {
                    let checkpoint = if file.checkpoint {
                        ", looks like a checkpoint"
                    } else {
                        ""
                    };
                    out.push_str(&format!(
                        "- {} ({}{checkpoint})\n",
                        file.path,
                        size_text(file.size_bytes)
                    ));
                }
                if written.files.len() > FILES_SHOWN {
                    out.push_str(&format!(
                        "And {} more.\n",
                        written.files.len() - FILES_SHOWN
                    ));
                }
                if written.truncated {
                    out.push_str(
                        "The folder was not looked through to the end: there may be more.\n",
                    );
                }
            }
        }

        let log = report::tail(&dir.join("output.log"));
        if log.is_empty() {
            out.push_str("\nIts log is empty or gone.\n");
        } else {
            let from = log.len().saturating_sub(LOG_LINES);
            out.push_str(&format!(
                "\nThe last {} lines of its log (what the script printed):\n",
                log.len() - from
            ));
            for line in &log[from..] {
                out.push_str(&format!("| {line}\n"));
            }
        }
        Ok(out)
    }

    fn get_metric_history(&self, args: &Map<String, Value>) -> Answer {
        let (exp, dir) = self.run_of(&need_text(args, "run_id")?)?;
        let metric = need_text(args, "metric")?.trim().to_string();
        let points = int_arg(args, "points", 50, 2, MAX_POINTS)?;
        let tracks = tracks(&series::read(&dir));
        let Some(track) = tracks.get(&metric) else {
            let names: Vec<&str> = tracks.keys().map(String::as_str).collect();
            return Err(if names.is_empty() {
                format!("The run {} has no metric history.", exp.id)
            } else {
                format!(
                    "The run {} has no metric {metric}. It has: {}.",
                    exp.id,
                    names.join(", ")
                )
            });
        };
        let shown = thin(track, points);
        let mut out = format!(
            "{metric} in run {} \"{}\": {} reading{}",
            exp.id,
            exp.name,
            track.len(),
            if track.len() == 1 { "" } else { "s" }
        );
        if shown.len() < track.len() {
            out.push_str(&format!(
                ", of which {} evenly spaced ones with the first and the last",
                shown.len()
            ));
        }
        out.push_str(".\nseconds  value\n");
        for (t, value) in shown {
            out.push_str(&format!("{}  {}\n", seconds(t), value_text(value)));
        }
        Ok(out)
    }

    fn compare_runs(&self, args: &Map<String, Value>) -> Answer {
        let Some(list) = args.get("run_ids") else {
            return Err("run_ids is needed: a list of 2 to 8 run ids.".into());
        };
        let given: Vec<String> = match list {
            Value::Array(items) => items
                .iter()
                .map(|item| match item {
                    Value::String(s) => Ok(s.clone()),
                    _ => Err("run_ids is a list of run ids, as text.".to_string()),
                })
                .collect::<Result<_, _>>()?,
            // Some models send the list as one piece of text.
            Value::String(text) => text
                .split([',', ' '])
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().to_string())
                .collect(),
            _ => return Err("run_ids is a list of 2 to 8 run ids.".into()),
        };
        if !(2..=8).contains(&given.len()) {
            return Err(format!("Give 2 to 8 runs to compare, not {}.", given.len()));
        }
        let mut runs: Vec<(Run, BTreeMap<String, Track>)> = Vec::new();
        for id in &given {
            let (exp, dir) = self.run_of(id)?;
            if runs.iter().any(|(run, _)| run.id == exp.id) {
                continue;
            }
            runs.push((Run::new(&exp, &dir), tracks(&series::read(&dir))));
        }
        if runs.len() < 2 {
            return Err("Those name one run only. Give 2 to 8 different runs.".into());
        }

        let mut out = format!(
            "{} runs, called by the last part of their id:\n",
            runs.len()
        );
        for (run, _) in &runs {
            let took = run
                .duration_secs
                .map(|s| format!(", took {}", format_duration(s)))
                .unwrap_or_default();
            out.push_str(&format!(
                "- {} = {} \"{}\", {}, started {}{took}\n",
                short_id(&run.id),
                run.id,
                run.name,
                run.state.label().to_lowercase(),
                run.created_at.format("%Y-%m-%d %H:%M UTC")
            ));
        }

        let names: BTreeSet<&String> = runs
            .iter()
            .flat_map(|(run, _)| run.hyperparams.keys())
            .collect();
        let mut differ = Vec::new();
        let mut shared = Vec::new();
        for name in names {
            let values: Vec<Option<&Value>> = runs
                .iter()
                .map(|(run, _)| run.hyperparams.get(name))
                .collect();
            if values.iter().all(|v| *v == values[0]) {
                if let Some(value) = values[0] {
                    shared.push(format!("{name}={}", setting_text(value)));
                }
            } else {
                let each: Vec<String> = runs
                    .iter()
                    .zip(&values)
                    .map(|((run, _), value)| {
                        format!(
                            "{} {}",
                            short_id(&run.id),
                            value.map(setting_text).unwrap_or_else(|| "not set".into())
                        )
                    })
                    .collect();
                differ.push(format!("- {name}: {}", each.join(", ")));
            }
        }
        if differ.is_empty() {
            out.push_str("Their settings are the same.\n");
        } else {
            out.push_str("Settings that differ:\n");
            for line in &differ {
                out.push_str(line);
                out.push('\n');
            }
        }
        if !shared.is_empty() {
            out.push_str(&format!("Settings they share: {}\n", shared.join(", ")));
        }

        let metrics: BTreeSet<&String> = runs
            .iter()
            .flat_map(|(run, tracks)| run.metrics.keys().chain(tracks.keys()))
            .collect();
        if metrics.is_empty() {
            out.push_str("None of them has results.\n");
        } else {
            out.push_str("Last results:\n");
            for name in metrics {
                let each: Vec<String> = runs
                    .iter()
                    .map(|(run, tracks)| {
                        let value = match run.metrics.get(name) {
                            Some(v) => number(*v),
                            None => match tracks.get(name).and_then(|t| t.last()) {
                                Some((_, None)) => "not a number at the end".into(),
                                _ => "none".into(),
                            },
                        };
                        format!("{} {value}", short_id(&run.id))
                    })
                    .collect();
                out.push_str(&format!("- {name}: {}\n", each.join(", ")));
            }
        }
        Ok(out)
    }

    // --- Data files -----------------------------------------------------------

    fn roots_text(&self) -> String {
        self.places
            .roots
            .iter()
            .map(|r| r.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// The file `given` names, if it is inside one of the roots.
    fn data_file(&self, given: &str) -> Result<PathBuf, String> {
        if self.places.roots.is_empty() {
            return Err("This server was given no folder to read data files in.".into());
        }
        let given = given.trim();
        let path = Path::new(given);
        let candidates: Vec<PathBuf> = if path.is_absolute() {
            vec![path.to_path_buf()]
        } else {
            self.places.roots.iter().map(|r| r.join(path)).collect()
        };
        for candidate in candidates {
            let Ok(real) = candidate.canonicalize() else {
                continue;
            };
            if !self.places.roots.iter().any(|root| real.starts_with(root)) {
                return Err(format!(
                    "{given} is outside the folders this server reads data in: {}.",
                    self.roots_text()
                ));
            }
            if real.is_file() {
                return Ok(real);
            }
        }
        Err(format!(
            "There is no file {given} in {}. list_datasets gives the data files there are.",
            self.roots_text()
        ))
    }

    fn list_datasets(&self) -> Answer {
        if self.places.roots.is_empty() {
            return Ok("This server was given no folder to read data files in.".into());
        }
        let mut out = String::new();
        for root in &self.places.roots {
            let mut found = Vec::new();
            let mut looked_at = 0;
            let complete = walk(root, 0, &mut found, &mut looked_at);
            found.sort();
            out.push_str(&format!("In {}: ", root.display()));
            if found.is_empty() {
                out.push_str("no data files.\n");
            } else {
                out.push_str(&format!(
                    "{} data file{}.\n",
                    found.len(),
                    if found.len() == 1 { "" } else { "s" }
                ));
                for path in found.iter().take(DATASETS_SHOWN) {
                    let size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
                    let shown = path.strip_prefix(root).unwrap_or(path);
                    out.push_str(&format!("- {} ({})\n", shown.display(), size_text(size)));
                }
                if found.len() > DATASETS_SHOWN {
                    out.push_str(&format!("And {} more.\n", found.len() - DATASETS_SHOWN));
                }
            }
            if !complete {
                out.push_str("The folder was not looked through to the end: there may be more.\n");
            }
        }
        Ok(out)
    }

    fn summarise_dataset(&self, args: &Map<String, Value>) -> Answer {
        let path = self.data_file(&need_text(args, "path")?)?;
        let summary = profile::profile(&path, 0, true).map_err(|e| sentence(&e))?;
        let mut out = profile::to_text(&summary);
        // The share of each value, for columns with few: counts alone make
        // "310, 50, 40" easy to misread as balanced.
        let mut shares = Vec::new();
        for column in &summary.columns {
            let with_value = summary.rows.saturating_sub(column.missing);
            if column.top.is_empty()
                || column.distinct_capped
                || column.distinct > 20
                || with_value == 0
            {
                continue;
            }
            let each: Vec<String> = column
                .top
                .iter()
                .map(|top| {
                    format!(
                        "{} {:.1}%",
                        top.value,
                        top.count as f64 * 100.0 / with_value as f64
                    )
                })
                .collect();
            shares.push(format!("- {}: {}", column.name, each.join(", ")));
        }
        if !shares.is_empty() {
            out.push_str("\nShare of each value, of the rows that have one:\n");
            out.push_str(&shares.join("\n"));
            out.push('\n');
        }
        Ok(out)
    }

    fn get_dataset_rows(&self, args: &Map<String, Value>) -> Answer {
        let from = int_arg(args, "from", 0, 0, usize::MAX >> 1)? as u64;
        let count = int_arg(args, "count", 20, 1, MAX_ROWS)?;
        let path = self.data_file(&need_text(args, "path")?)?;
        let page = rows::page(&path, from, count, true).map_err(|e| sentence(&e))?;
        Ok(rows::to_text(&page))
    }
}

/// Looks for data files under `dir`. False when a bound stopped the look.
fn walk(dir: &Path, depth: usize, found: &mut Vec<PathBuf>, looked_at: &mut usize) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return true;
    };
    let mut complete = true;
    for entry in entries.flatten() {
        *looked_at += 1;
        if *looked_at > DATASETS_LOOKED_AT || found.len() > DATASETS_SHOWN * 5 {
            return false;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with('.') {
            continue;
        }
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if kind.is_dir() {
            if SKIPPED_FOLDERS.contains(&name.as_str()) {
                continue;
            }
            if depth + 1 >= DATASETS_DEPTH {
                complete = false;
                continue;
            }
            complete &= walk(&entry.path(), depth + 1, found, looked_at);
        } else if kind.is_file() {
            let ending = name.rsplit_once('.').map(|(_, e)| e.to_lowercase());
            if ending.is_some_and(|e| DATA_ENDINGS.contains(&e.as_str())) {
                found.push(entry.path());
            }
        }
    }
    complete
}

// --- How a metric went --------------------------------------------------------

/// The readings of one metric: seconds from the start, and the value, or
/// nothing where the script printed one that is not a number.
type Track = Vec<(f64, Option<f64>)>;

fn tracks(points: &[Point]) -> BTreeMap<String, Track> {
    let mut tracks: BTreeMap<String, Track> = BTreeMap::new();
    for point in points {
        for (name, value) in &point.values {
            tracks
                .entry(name.clone())
                .or_default()
                .push((point.t, Some(*value)));
        }
        for name in &point.not_numbers {
            tracks
                .entry(name.clone())
                .or_default()
                .push((point.t, None));
        }
    }
    tracks
}

/// Metrics with "loss" in their name first: they are what is asked about.
fn ordered(tracks: &BTreeMap<String, Track>) -> Vec<(&String, &Track)> {
    let mut list: Vec<(&String, &Track)> = tracks.iter().collect();
    list.sort_by_key(|(name, _)| (!name.contains("loss"), (*name).clone()));
    list
}

/// At most `max` readings, evenly spaced, with the first and the last.
fn thin(track: &Track, max: usize) -> Vec<(f64, Option<f64>)> {
    let max = max.max(2);
    if track.len() <= max {
        return track.clone();
    }
    let last = track.len() - 1;
    let mut kept = Vec::with_capacity(max);
    let mut previous = usize::MAX;
    for i in 0..max {
        let index = i * last / (max - 1);
        if index != previous {
            kept.push(track[index]);
            previous = index;
        }
    }
    kept
}

/// What stands out in a run, as facts worked out from its record: the
/// lines a reader, or a small model, must not miss. Nothing here is a
/// guess at a cause.
fn worth_a_look(state: report::State, tracks: &BTreeMap<String, Track>) -> Vec<String> {
    let mut lines = Vec::new();
    match state {
        report::State::Failed => lines.push(
            "It failed: the script ended with an error. The last lines of its log usually say why."
                .into(),
        ),
        report::State::Interrupted => lines.push("It was interrupted before it ended.".into()),
        report::State::Unfollowed => lines.push(
            "It runs on another machine and nobody is following it now: where it stands there is not known here."
                .into(),
        ),
        _ => {}
    }
    for (name, track) in ordered(tracks) {
        let first_bad = track.iter().find(|(_, v)| v.is_none()).map(|(t, _)| *t);
        let ended_bad = matches!(track.last(), Some((_, None)));
        if let Some(t) = first_bad {
            lines.push(format!(
                "{name} stopped being a number (NaN or infinite) at {} s{}.",
                seconds(t),
                if ended_bad {
                    " and was not one at the end"
                } else {
                    ", and was a number again later"
                }
            ));
        }
        let numbers: Vec<(f64, f64)> = track
            .iter()
            .filter_map(|&(t, v)| v.map(|v| (t, v)))
            .collect();
        if numbers.len() < 3 {
            continue;
        }
        let (_, first) = numbers[0];
        let (_, last) = numbers[numbers.len() - 1];
        if name.contains("loss") && first > 0.0 {
            let lowest = numbers
                .iter()
                .copied()
                .fold(numbers[0], |a, b| if b.1 < a.1 { b } else { a });
            if last > first * 10.0 {
                lines.push(format!(
                    "{name} grew instead of falling: its last number, {}, is {} times its first, {}.",
                    number(last),
                    number(last / first),
                    number(first)
                ));
            } else if lowest.1 < first && last > lowest.1 * 3.0 && lowest.1 > 0.0 {
                lines.push(format!(
                    "{name} fell to {} at {} s and then rose again, to {} at the end.",
                    number(lowest.1),
                    seconds(lowest.0),
                    number(last)
                ));
            }
        }
        if name.contains("acc") && numbers.iter().all(|&(_, v)| v == 0.0) {
            lines.push(format!("{name} was 0 at every reading."));
        }
    }
    lines
}

/// How one metric went over a run, in a few sentences.
fn track_text(name: &str, track: &Track) -> String {
    let Some(&(first_t, _)) = track.first() else {
        return format!("{name}: no readings.");
    };
    let last_t = track.last().map(|r| r.0).unwrap_or(first_t);
    let mut out = format!(
        "{name}: {} reading{} from {} s to {} s.",
        track.len(),
        if track.len() == 1 { "" } else { "s" },
        seconds(first_t),
        seconds(last_t)
    );
    let numbers: Vec<(f64, f64)> = track
        .iter()
        .filter_map(|&(t, v)| v.map(|v| (t, v)))
        .collect();
    let not_numbers: Vec<f64> = track
        .iter()
        .filter(|(_, v)| v.is_none())
        .map(|(t, _)| *t)
        .collect();
    if numbers.is_empty() {
        out.push_str(" None of them was a number.");
        return out;
    }
    if not_numbers.is_empty() && numbers.iter().all(|&(_, v)| v == numbers[0].1) {
        out.push_str(&format!(" Always {}.", number(numbers[0].1)));
        return out;
    }
    let first = track[0].1;
    let last = track[track.len() - 1].1;
    out.push_str(&format!(
        " First {}, last {}.",
        value_text(first),
        value_text(last)
    ));
    if numbers.len() > 1 {
        let lowest = numbers
            .iter()
            .copied()
            .fold(numbers[0], |a, b| if b.1 < a.1 { b } else { a });
        let highest = numbers
            .iter()
            .copied()
            .fold(numbers[0], |a, b| if b.1 > a.1 { b } else { a });
        out.push_str(&format!(
            " Lowest {} at {} s, highest {} at {} s.",
            number(lowest.1),
            seconds(lowest.0),
            number(highest.1),
            seconds(highest.0)
        ));
    }
    if let Some(first_bad) = not_numbers.first() {
        out.push_str(&format!(
            " Not a number (NaN or infinite) in {} reading{}, the first at {} s.",
            not_numbers.len(),
            if not_numbers.len() == 1 { "" } else { "s" },
            seconds(*first_bad)
        ));
    }
    if track.len() > 2 {
        let shape: Vec<String> = thin(track, SHAPE_POINTS)
            .iter()
            .map(|(_, v)| value_text(*v))
            .collect();
        out.push_str(&format!(" Over the run: {}.", shape.join(", ")));
    }
    out
}

// --- Words for values -----------------------------------------------------------

/// How many bytes from the end of a history `ended_not_numbers` reads.
const HISTORY_TAIL: u64 = 64 * 1024;

/// The metrics whose last reading in a run was not a number, from the end
/// of its history only, so that listing many long runs stays quick. A
/// metric last printed before that end is not named: the list then says
/// less, never something false.
fn ended_not_numbers(dir: &Path) -> Vec<String> {
    use std::io::{Read, Seek, SeekFrom};
    let Ok(mut file) = std::fs::File::open(dir.join(series::FILE_NAME)) else {
        return Vec::new();
    };
    let size = file.metadata().map(|m| m.len()).unwrap_or(0);
    let from = size.saturating_sub(HISTORY_TAIL);
    let mut bytes = Vec::new();
    if file.seek(SeekFrom::Start(from)).is_err() || file.read_to_end(&mut bytes).is_err() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&bytes);
    let mut last: BTreeMap<String, bool> = BTreeMap::new();
    for (i, line) in text.lines().enumerate() {
        // Reading from the middle of the file starts in the middle of a line.
        if i == 0 && from > 0 {
            continue;
        }
        let Ok(point) = serde_json::from_str::<Point>(line) else {
            continue;
        };
        for name in point.values.keys() {
            last.insert(name.clone(), true);
        }
        for name in point.not_numbers {
            last.insert(name, false);
        }
    }
    last.into_iter()
        .filter(|(_, number)| !number)
        .map(|(name, _)| name)
        .collect()
}

fn run_line(run: &Run, ended_not_numbers: &[String]) -> String {
    let mut line = format!(
        "{} \"{}\", {}, started {}",
        run.id,
        run.name,
        run.state.label().to_lowercase(),
        run.created_at.format("%Y-%m-%d %H:%M UTC")
    );
    if let Some(secs) = run.duration_secs {
        line.push_str(&format!(", took {}", format_duration(secs)));
    }
    line.push_str(&format!(". Settings: {}.", settings_text(&run.hyperparams)));
    let mut results = Vec::new();
    if !run.metrics.is_empty() {
        results.push(results_text(&run.metrics));
    }
    for name in ended_not_numbers {
        results.push(format!("{name} not a number at the end"));
    }
    if results.is_empty() {
        results.push("none".into());
    }
    line.push_str(&format!(" Last results: {}.", results.join("; ")));
    if !run.tags.is_empty() {
        line.push_str(&format!(" Tags: {}.", run.tags.join(", ")));
    }
    if run.note.is_some() {
        line.push_str(" Has a note.");
    }
    line
}

fn settings_text(settings: &BTreeMap<String, Value>) -> String {
    if settings.is_empty() {
        return "none named".into();
    }
    settings
        .iter()
        .map(|(name, value)| format!("{name}={}", setting_text(value)))
        .collect::<Vec<_>>()
        .join(", ")
}

fn setting_text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn results_text(metrics: &BTreeMap<String, f64>) -> String {
    if metrics.is_empty() {
        return "none".into();
    }
    let mut list: Vec<(&String, &f64)> = metrics.iter().collect();
    list.sort_by_key(|(name, _)| (!name.contains("loss"), (*name).clone()));
    list.iter()
        .map(|(name, value)| format!("{name} {}", number(**value)))
        .collect::<Vec<_>>()
        .join(", ")
}

/// A number in few characters: five significant digits, or powers of ten
/// for very large and very small ones.
fn number(value: f64) -> String {
    if !value.is_finite() {
        return "not a number".into();
    }
    if value == 0.0 {
        return "0".into();
    }
    let size = value.abs();
    if (1e-4..1e7).contains(&size) {
        let decimals = (4 - size.log10().floor() as i32).clamp(0, 9) as usize;
        let text = format!("{value:.decimals$}");
        if text.contains('.') {
            text.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            text
        }
    } else {
        format!("{value:.3e}")
    }
}

fn value_text(value: Option<f64>) -> String {
    match value {
        Some(v) => number(v),
        None => "NaN".into(),
    }
}

fn seconds(t: f64) -> String {
    if t < 10.0 {
        format!("{t:.1}")
    } else {
        format!("{t:.0}")
    }
}

pub(crate) fn size_text(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["bytes", "KB", "MB", "GB", "TB"];
    let mut size = bytes as f64;
    let mut unit = 0;
    while size >= 1000.0 && unit < UNITS.len() - 1 {
        size /= 1000.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} bytes")
    } else {
        format!("{size:.1} {}", UNITS[unit])
    }
}

/// The last part of a run id, which tells runs apart in a comparison.
fn short_id(id: &str) -> &str {
    id.rsplit('-').next().unwrap_or(id)
}

/// An error as one sentence, with its causes.
fn sentence(error: &anyhow::Error) -> String {
    let mut text = format!("{error:#}");
    if let Some(first) = text.get(..1) {
        let upper = first.to_uppercase();
        text.replace_range(..1, &upper);
    }
    if !text.ends_with('.') {
        text.push('.');
    }
    text
}

/// Text cut to `MAX_TEXT`, with the cut said.
fn bounded(text: &str) -> String {
    if text.len() <= MAX_TEXT {
        return text.to_string();
    }
    let mut end = MAX_TEXT;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    let cut = text[..end].rfind('\n').unwrap_or(end);
    format!(
        "{}\n(Cut here: the rest is more than one answer holds.)",
        &text[..cut]
    )
}

// --- Arguments ------------------------------------------------------------------

fn tool(name: &str, title: &str, description: &str, properties: Value, required: &[&str]) -> Value {
    json!({
        "name": name,
        "title": title,
        "description": description,
        "inputSchema": {"type": "object", "properties": properties, "required": required},
        "annotations": {
            "title": title,
            "readOnlyHint": true,
            "destructiveHint": false,
            "idempotentHint": true,
            "openWorldHint": false
        }
    })
}

fn text_arg(args: &Map<String, Value>, key: &str) -> Result<Option<String>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) if s.trim().is_empty() => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(Value::Number(n)) => Ok(Some(n.to_string())),
        Some(_) => Err(format!("{key} is text.")),
    }
}

fn need_text(args: &Map<String, Value>, key: &str) -> Result<String, String> {
    text_arg(args, key)?.ok_or_else(|| format!("{key} is needed."))
}

/// A whole number from `low` to `high`. Given as text, as small models
/// sometimes give numbers, it is read too.
fn int_arg(
    args: &Map<String, Value>,
    key: &str,
    default: usize,
    low: usize,
    high: usize,
) -> Result<usize, String> {
    let value = match args.get(key) {
        None | Some(Value::Null) => return Ok(default),
        Some(Value::Number(n)) => n.as_f64(),
        Some(Value::String(s)) => s.trim().parse::<f64>().ok(),
        Some(_) => None,
    };
    match value {
        Some(v) if v.fract() == 0.0 && v >= low as f64 && v <= high as f64 => Ok(v as usize),
        _ => Err(format!("{key} is a whole number from {low} to {high}.")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::experiments::store::ExperimentStatus;
    use chrono::Utc;
    use std::collections::HashMap;

    struct Rig {
        _home: tempfile::TempDir,
        tools: Tools,
        data: PathBuf,
    }

    fn rig() -> Rig {
        let home = tempfile::tempdir().unwrap();
        let runs_dir = home.path().join("experiments");
        let data = home.path().join("project");
        std::fs::create_dir_all(&runs_dir).unwrap();
        std::fs::create_dir_all(data.join("data")).unwrap();
        let data = data.canonicalize().unwrap();
        let tools = Tools::new(Places {
            runs_db: runs_dir.join("experiments.db"),
            runs_dir,
            roots: vec![data.clone()],
        });
        Rig {
            _home: home,
            tools,
            data,
        }
    }

    /// Records a run with a history of `loss` readings (NaN for a reading
    /// that was not a number).
    fn record(rig: &Rig, id: &str, lr: f64, losses: &[f64], status: ExperimentStatus) {
        let store = ExperimentStore::open(&rig.tools.places.runs_db).unwrap();
        let last = losses.last().copied().unwrap_or(0.0);
        let metrics: HashMap<String, f64> = if last.is_finite() {
            HashMap::from([("loss".into(), last)])
        } else {
            HashMap::new()
        };
        store
            .insert(&Experiment {
                id: id.into(),
                name: "train".into(),
                status: status.clone(),
                hyperparams: HashMap::from([
                    ("lr".into(), json!(lr)),
                    ("epochs".into(), json!(10)),
                ]),
                metrics,
                created_at: Utc::now(),
                finished_at: None,
                git_commit: None,
                script: Some("train.py".into()),
                duration_secs: Some(12.0),
            })
            .unwrap();
        let dir = rig.tools.places.runs_dir.join(id);
        std::fs::create_dir_all(&dir).unwrap();
        let mut writer = series::Writer::create(&dir).unwrap();
        for (i, loss) in losses.iter().enumerate() {
            writer
                .append(
                    i as f64,
                    &HashMap::from([("loss".into(), *loss), ("step".into(), i as f64)]),
                )
                .unwrap();
        }
        std::fs::write(
            dir.join("output.log"),
            losses
                .iter()
                .enumerate()
                .map(|(i, l)| format!("step {i} loss: {l}\n"))
                .collect::<String>(),
        )
        .unwrap();
    }

    fn call(rig: &Rig, name: &str, args: Value) -> Answer {
        let Value::Object(map) = args else {
            panic!("arguments are an object")
        };
        rig.tools.call(name, &map).expect("the tool is there")
    }

    const GOOD: &str = "exp-20261116-100000-aaaa1111";
    const BAD: &str = "exp-20261116-110000-bbbb2222";

    #[test]
    fn every_tool_only_reads_and_says_so() {
        let rig = rig();
        let tools = rig.tools.definitions();
        assert_eq!(tools.len(), 9);
        for tool in &tools {
            assert_eq!(tool["annotations"]["readOnlyHint"], true, "{tool}");
            assert_eq!(tool["annotations"]["destructiveHint"], false);
            assert_eq!(tool["inputSchema"]["type"], "object");
            let text = tool.to_string();
            assert!(
                !text.contains('\u{2014}') && !text.contains('\u{2013}'),
                "{text}"
            );
            assert!(rig
                .tools
                .call(tool["name"].as_str().unwrap(), &Map::new())
                .is_some());
        }
        assert!(rig.tools.call("delete_run", &Map::new()).is_none());
    }

    #[test]
    fn with_no_runs_the_tools_say_how_one_is_made() {
        let rig = rig();
        let text = call(&rig, "list_runs", json!({})).unwrap();
        assert!(text.contains("zernel run"), "{text}");
        let error = call(&rig, "get_run", json!({"run_id": GOOD})).unwrap_err();
        assert!(error.contains("No runs are recorded"), "{error}");
        // Looking did not make a store.
        assert!(!rig.tools.places.runs_db.exists());
    }

    #[test]
    fn a_run_that_diverged_says_when_its_loss_stopped_being_a_number() {
        let rig = rig();
        record(
            &rig,
            BAD,
            0.9,
            &[2.3, 1.1, 0.9, 1.7, 40.0, 3.0e5, f64::NAN, f64::NAN],
            ExperimentStatus::Done,
        );
        let text = call(&rig, "get_run", json!({"run_id": BAD})).unwrap();
        assert!(text.contains("Settings: epochs=10, lr=0.9"), "{text}");
        assert!(
            text.contains("Last results: loss has none, as its last reading was not a number"),
            "{text}"
        );
        assert!(
            text.contains("Not a number (NaN or infinite) in 2 readings, the first at 6.0 s"),
            "{text}"
        );
        assert!(
            text.contains("Lowest 0.9 at 2.0 s, highest 300000 at 5.0 s"),
            "{text}"
        );
        assert!(
            text.contains("Over the run: 2.3, 1.1, 0.9, 1.7, 40, 300000, NaN, NaN."),
            "{text}"
        );
        assert!(text.contains("| step 7 loss: NaN"), "{text}");
        assert!(
            text.contains(
                "Worth a look:\n- loss stopped being a number (NaN or infinite) at 6.0 s and was not one at the end.\n"
            ),
            "{text}"
        );
        assert!(
            text.contains("- loss grew instead of falling: its last number, 300000, is 130435 times its first, 2.3."),
            "{text}"
        );
        // The last part of an id is enough.
        let short = call(&rig, "get_run", json!({"run_id": "bbbb2222"})).unwrap();
        assert_eq!(short, text);
    }

    #[test]
    fn runs_are_listed_compared_and_their_history_given() {
        let rig = rig();
        record(
            &rig,
            GOOD,
            0.01,
            &[2.3, 1.0, 0.5, 0.25],
            ExperimentStatus::Done,
        );
        record(&rig, BAD, 0.9, &[2.3, f64::NAN], ExperimentStatus::Failed);

        let list = call(&rig, "list_runs", json!({})).unwrap();
        assert!(list.starts_with("2 runs, newest first."), "{list}");
        assert!(list.contains(GOOD) && list.contains(BAD));
        assert!(list.contains("loss 0.25"), "{list}");
        // A loss that ended as NaN is said in the list too, not left out.
        assert!(
            list.contains("Last results: loss not a number at the end."),
            "{list}"
        );
        let failed = call(&rig, "list_runs", json!({"state": "failed"})).unwrap();
        assert!(failed.contains(BAD) && !failed.contains(GOOD), "{failed}");
        let one = call(&rig, "list_runs", json!({"limit": "1"})).unwrap();
        assert!(one.starts_with("1 of 2 runs, newest first."), "{one}");
        // Ordered by a result: the run without one comes last.
        let ordered = call(&rig, "list_runs", json!({"order_by": "loss"})).unwrap();
        assert!(
            ordered.starts_with("2 runs, ordered by loss, lowest first; 1 without loss at the end.\n- exp-20261116-100000-aaaa1111"),
            "{ordered}"
        );
        let by_lr = call(
            &rig,
            "list_runs",
            json!({"order_by": "lr", "highest_first": true}),
        )
        .unwrap();
        assert!(
            by_lr.contains("highest first.\n- exp-20261116-110000-bbbb2222"),
            "{by_lr}"
        );
        let unknown = call(&rig, "list_runs", json!({"order_by": "speed"})).unwrap_err();
        assert!(unknown.contains("has a number named speed"), "{unknown}");

        let compared = call(&rig, "compare_runs", json!({"run_ids": [GOOD, BAD]})).unwrap();
        assert!(
            compared.contains("- lr: aaaa1111 0.01, bbbb2222 0.9"),
            "{compared}"
        );
        assert!(
            compared.contains("Settings they share: epochs=10"),
            "{compared}"
        );
        assert!(
            compared.contains("- loss: aaaa1111 0.25, bbbb2222 not a number at the end"),
            "{compared}"
        );

        let history = call(
            &rig,
            "get_metric_history",
            json!({"run_id": GOOD, "metric": "loss", "points": 2}),
        )
        .unwrap();
        assert!(
            history.contains("4 readings, of which 2 evenly spaced"),
            "{history}"
        );
        assert!(history.contains("0.0  2.3\n3.0  0.25"), "{history}");
        let missing = call(
            &rig,
            "get_metric_history",
            json!({"run_id": GOOD, "metric": "accuracy"}),
        )
        .unwrap_err();
        assert!(missing.contains("It has: loss, step."), "{missing}");
    }

    #[test]
    fn wrong_arguments_are_answered_in_words_the_model_can_act_on() {
        let rig = rig();
        record(&rig, GOOD, 0.01, &[1.0], ExperimentStatus::Done);
        let cases = [
            ("get_run", json!({}), "run_id is needed."),
            (
                "get_run",
                json!({"run_id": "../../etc/passwd"}),
                "is not the id of a run",
            ),
            (
                "get_run",
                json!({"run_id": "zzzz9999"}),
                "There is no run zzzz9999",
            ),
            (
                "list_runs",
                json!({"limit": 0}),
                "limit is a whole number from 1 to 100.",
            ),
            ("list_runs", json!({"state": "won"}), "is not a state"),
            (
                "compare_runs",
                json!({"run_ids": [GOOD]}),
                "Give 2 to 8 runs",
            ),
            (
                "compare_runs",
                json!({"run_ids": [GOOD, GOOD]}),
                "name one run only",
            ),
            (
                "get_dataset_rows",
                json!({"path": "data/x.csv", "count": 500}),
                "count is a whole number from 1 to 50.",
            ),
        ];
        for (tool, args, expected) in cases {
            let error = call(&rig, tool, args.clone()).unwrap_err();
            assert!(error.contains(expected), "{tool} {args}: {error}");
        }
    }

    #[test]
    fn data_files_are_read_inside_the_given_folders_only() {
        let rig = rig();
        std::fs::write(
            rig.data.join("data").join("reviews.csv"),
            "text,label\ngood,1\nbad,0\nfine,1\n",
        )
        .unwrap();
        std::fs::create_dir_all(rig.data.join(".venv")).unwrap();
        std::fs::write(rig.data.join(".venv").join("hidden.csv"), "a\n1\n").unwrap();
        std::fs::create_dir_all(rig.data.join("node_modules")).unwrap();
        std::fs::write(rig.data.join("node_modules").join("x.csv"), "a\n1\n").unwrap();

        let list = call(&rig, "list_datasets", json!({})).unwrap();
        assert!(list.contains("1 data file."), "{list}");
        assert!(list.contains("reviews.csv (31 bytes)"), "{list}");

        let summary = call(
            &rig,
            "summarise_dataset",
            json!({"path": "data/reviews.csv"}),
        )
        .unwrap();
        assert!(summary.contains("3 rows"), "{summary}");
        assert!(
            summary.contains("Share of each value, of the rows that have one:\n- text: "),
            "{summary}"
        );
        assert!(summary.contains("- label: 1 66.7%, 0 33.3%"), "{summary}");
        let rows = call(
            &rig,
            "get_dataset_rows",
            json!({"path": "data/reviews.csv", "from": 1, "count": 1}),
        )
        .unwrap();
        assert!(rows.contains("bad\t0"), "{rows}");

        // Outside the folder, by a path or by climbing out of it.
        let outside = rig._home.path().join("secret.csv");
        std::fs::write(&outside, "a\n1\n").unwrap();
        for path in [outside.display().to_string(), "../secret.csv".to_string()] {
            let error = call(&rig, "summarise_dataset", json!({"path": path})).unwrap_err();
            assert!(error.contains("is outside the folders"), "{path}: {error}");
        }
        let error = call(&rig, "summarise_dataset", json!({"path": "none.csv"})).unwrap_err();
        assert!(error.contains("list_datasets gives"), "{error}");
    }

    #[test]
    fn what_stands_out_in_a_run_is_said_first_and_only_as_facts() {
        let track = |values: &[f64]| -> Track {
            values
                .iter()
                .enumerate()
                .map(|(i, v)| (i as f64, v.is_finite().then_some(*v)))
                .collect()
        };
        let tracks = BTreeMap::from([
            ("loss".to_string(), track(&[2.0, 0.5, 0.4, 1.6])),
            ("accuracy".to_string(), track(&[0.0, 0.0, 0.0])),
            ("grad_norm".to_string(), track(&[1.0, f64::NAN, 1.0])),
        ]);
        assert_eq!(
            worth_a_look(report::State::Failed, &tracks),
            [
                "It failed: the script ended with an error. The last lines of its log usually say why.",
                "loss fell to 0.4 at 2.0 s and then rose again, to 1.6 at the end.",
                "accuracy was 0 at every reading.",
                "grad_norm stopped being a number (NaN or infinite) at 1.0 s, and was a number again later.",
            ]
        );
        // A run that went as runs should has nothing that stands out.
        let calm = BTreeMap::from([("loss".to_string(), track(&[2.0, 1.0, 0.5, 0.45]))]);
        assert!(worth_a_look(report::State::Done, &calm).is_empty());
    }

    #[test]
    fn an_answer_is_cut_where_it_would_be_too_long_and_says_so() {
        let long: String = (0..2000).map(|i| format!("line {i}\n")).collect();
        let cut = bounded(&long);
        assert!(cut.len() <= MAX_TEXT + 80);
        assert!(cut.ends_with("(Cut here: the rest is more than one answer holds.)"));
        assert_eq!(bounded("short"), "short");
    }

    #[test]
    fn numbers_are_short() {
        assert_eq!(number(0.123456789), "0.12346");
        assert_eq!(number(2.0), "2");
        assert_eq!(number(1234.5678), "1234.6");
        assert_eq!(number(1.5e-5), "1.500e-5");
        assert_eq!(number(-0.25), "-0.25");
        assert_eq!(number(f64::NAN), "not a number");
    }
}
