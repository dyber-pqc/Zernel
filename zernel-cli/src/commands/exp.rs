// Copyright (C) 2026 Dyber, Inc. — Proprietary

use crate::experiments::compare;
use crate::experiments::report::{self, ListReport, Run, ShowReport, SCHEMA};
use crate::experiments::store::ExperimentStore;
use crate::experiments::tracker;
use crate::experiments::{notes, outputs, usage};
use anyhow::{anyhow, bail, Result};
use clap::Subcommand;

#[derive(Subcommand)]
pub enum ExpCommands {
    /// List all experiments
    List {
        /// Maximum number of experiments to show
        #[arg(short, long, default_value = "20")]
        limit: usize,
        /// Print JSON for other programs to read
        #[arg(long)]
        json: bool,
        /// Only experiments with this tag
        #[arg(long)]
        tag: Option<String>,
    },
    /// Compare two experiments
    Compare {
        /// First experiment ID
        a: String,
        /// Second experiment ID
        b: String,
    },
    /// Show details of an experiment
    Show {
        /// Experiment ID
        id: String,
        /// Print JSON for other programs to read, with the metric history
        #[arg(long)]
        json: bool,
        /// With --json: the most points of history to give
        #[arg(long, default_value_t = report::DEFAULT_POINTS)]
        points: usize,
    },
    /// Delete an experiment, its log and its metric history
    Delete {
        /// Experiment ID
        id: String,
    },
    /// Write a note on an experiment, or show the one it has
    Note {
        /// Experiment ID
        id: String,
        /// The note. Without it, the note the experiment has is shown
        text: Vec<String>,
        /// Take the note away
        #[arg(long, conflicts_with = "text")]
        clear: bool,
    },
    /// Give an experiment tags, to find it by
    Tag {
        /// Experiment ID
        id: String,
        /// The tags to add
        #[arg(required = true)]
        tags: Vec<String>,
    },
    /// Take tags off an experiment
    Untag {
        /// Experiment ID
        id: String,
        /// The tags to take off
        #[arg(required = true)]
        tags: Vec<String>,
    },
    /// Bring a file a run wrote on its machine to the folder it was started from here
    Fetch {
        /// Experiment ID
        id: String,
        /// The file, as the run's list of files names it
        path: String,
        /// Put it under this folder instead
        #[arg(long, value_name = "FOLDER")]
        to: Option<std::path::PathBuf>,
        /// Print JSON for other programs to read
        #[arg(long)]
        json: bool,
    },
}

/// The folder of a run that is in the records. Only an id of the kind
/// zernel makes is ever turned into a path.
fn folder_of(store: &ExperimentStore, id: &str) -> Result<std::path::PathBuf> {
    if !tracker::is_experiment_id(id) || store.get(id)?.is_none() {
        bail!("experiment not found: {id}");
    }
    Ok(tracker::experiment_dir(id))
}

pub async fn run(cmd: ExpCommands) -> Result<()> {
    let db_path = tracker::experiments_db_path();
    let store = ExperimentStore::open(&db_path)?;

    match cmd {
        ExpCommands::List { limit, json, tag } => {
            let experiments = match &tag {
                None => store.list(limit)?,
                Some(tag) => {
                    notes::check_tag(tag)?;
                    // Tags are kept with the runs, not in the store: all
                    // runs are looked through, and the newest that have
                    // the tag are kept.
                    let mut tagged = store.list(usize::MAX >> 1)?;
                    tagged.retain(|exp| {
                        notes::read(&tracker::experiment_dir(&exp.id))
                            .tags
                            .contains(tag)
                    });
                    tagged.truncate(limit);
                    tagged
                }
            };

            if json {
                let report = ListReport {
                    schema: SCHEMA,
                    runs: experiments
                        .iter()
                        .map(|exp| Run::new(exp, &tracker::experiment_dir(&exp.id)))
                        .collect(),
                };
                println!("{}", serde_json::to_string(&report)?);
                return Ok(());
            }

            if experiments.is_empty() {
                match &tag {
                    Some(tag) => println!("No experiments have the tag {tag}."),
                    None => {
                        println!("No experiments yet. Run `zernel run <script>` to create one.")
                    }
                }
                return Ok(());
            }

            let header = format!(
                "{:<28} {:<24} {:<12} {:>10} {:>10} {:>10}  {}",
                "ID", "Name", "Status", "Loss", "Acc", "Duration", "Tags"
            );
            println!("{header}");
            println!("{}", "-".repeat(105));

            for exp in &experiments {
                let loss = exp
                    .metrics
                    .get("loss")
                    .map(|v| metric_text(*v, 4))
                    .unwrap_or_else(|| "-".into());
                let acc = exp
                    .metrics
                    .get("accuracy")
                    .map(|v| metric_text(*v, 4))
                    .unwrap_or_else(|| "-".into());
                let duration = exp
                    .duration_secs
                    .map(format_duration)
                    .unwrap_or_else(|| "-".into());
                let dir = tracker::experiment_dir(&exp.id);
                let state = report::state(exp, &dir);
                let tags = notes::read(&dir).tags.join(" ");

                println!(
                    "{:<28} {:<24} {:<12} {:>10} {:>10} {:>10}  {}",
                    exp.id, exp.name, state, loss, acc, duration, tags
                );
            }
        }
        ExpCommands::Compare { a, b } => {
            let exp_a = store
                .get(&a)?
                .ok_or_else(|| anyhow::anyhow!("experiment not found: {a}"))?;
            let exp_b = store
                .get(&b)?
                .ok_or_else(|| anyhow::anyhow!("experiment not found: {b}"))?;
            println!("{}", compare::compare(&exp_a, &exp_b));
        }
        ExpCommands::Show { id, json, points } => {
            let exp = store
                .get(&id)?
                .ok_or_else(|| anyhow::anyhow!("experiment not found: {id}"))?;
            let dir = tracker::experiment_dir(&exp.id);

            if json {
                let report = ShowReport::new(&exp, &dir, points);
                println!("{}", serde_json::to_string(&report)?);
                return Ok(());
            }

            println!("Experiment: {}", exp.id);
            println!("  Name:       {}", exp.name);
            println!("  Status:     {}", report::state(&exp, &dir));
            println!("  Script:     {}", exp.script.as_deref().unwrap_or("-"));
            let machine = report::RunMachine::read(&dir);
            if let Some(machine) = &machine {
                println!("  Ran on:     {} ({})", machine.name, machine.address);
                println!(
                    "  Exchange:   {}",
                    machine.kex_label.as_deref().unwrap_or("not read")
                );
            }
            println!("  Git commit: {}", exp.git_commit.as_deref().unwrap_or("-"));
            println!(
                "  Created:    {}",
                exp.created_at.format("%Y-%m-%d %H:%M:%S UTC")
            );
            if let Some(f) = exp.finished_at {
                println!("  Finished:   {}", f.format("%Y-%m-%d %H:%M:%S UTC"));
            }
            if let Some(d) = exp.duration_secs {
                println!("  Duration:   {}", format_duration(d));
            }
            let said = notes::read(&dir);
            if !said.tags.is_empty() {
                println!("  Tags:       {}", said.tags.join(" "));
            }
            if let Some(note) = &said.note {
                let mut lines = note.lines();
                println!("  Note:       {}", lines.next().unwrap_or_default());
                for line in lines {
                    println!("              {line}");
                }
            }
            if let Some(used) = usage::read_summary(&dir) {
                println!("  Machine:    {}", used.in_words());
                println!("              from {} looks while it ran", used.samples);
            }
            // Runs from before this was recorded say nothing.
            match crate::experiments::context::read(&dir)
                .and_then(|c| c.cpu_scheduler)
                .as_deref()
            {
                Some("zernel") => println!("  CPU:        first, by Zernel's scheduling policy"),
                Some(_) => println!("  CPU:        scheduled by the kernel's own scheduler"),
                None => {}
            }

            if !exp.hyperparams.is_empty() {
                println!("\n  Hyperparameters:");
                let mut sorted: Vec<_> = exp.hyperparams.iter().collect();
                sorted.sort_by_key(|(k, _)| (*k).clone());
                for (k, v) in sorted {
                    println!("    {k}: {v}");
                }
            }

            if !exp.metrics.is_empty() {
                println!("\n  Metrics:");
                let mut sorted: Vec<_> = exp.metrics.iter().collect();
                sorted.sort_by_key(|(k, _)| (*k).clone());
                for (k, v) in sorted {
                    println!("    {k}: {}", metric_text(*v, 6));
                }
            }

            if let Some(written) = outputs::read(&dir) {
                if !written.files.is_empty() {
                    match &written.machine {
                        Some(on) => println!(
                            "\n  Files written in its folder on {on} while it ran. They stay there: zernel exp fetch {} <path>",
                            exp.id
                        ),
                        None => println!("\n  Files written in its folder while it ran:"),
                    }
                    for file in written.files.iter().take(20) {
                        let what = if file.checkpoint {
                            "  looks like a checkpoint"
                        } else {
                            ""
                        };
                        println!("    {} ({} bytes){what}", file.path, file.size_bytes);
                    }
                    if written.files.len() > 20 {
                        println!("    and {} more", written.files.len() - 20);
                    }
                    if written.truncated {
                        println!(
                            "    The folder was not looked through to the end: there may be more."
                        );
                    }
                }
            }
        }
        ExpCommands::Delete { id } => {
            if store.delete(&id)? {
                // The folder is named after the id, so only an id of the
                // kind zernel makes is ever turned into a path to remove.
                if tracker::is_experiment_id(&id) {
                    let dir = tracker::experiment_dir(&id);
                    if dir.is_dir() {
                        std::fs::remove_dir_all(&dir)?;
                    }
                }
                println!("Deleted experiment: {id}");
            } else {
                anyhow::bail!("experiment not found: {id}");
            }
        }
        ExpCommands::Note { id, text, clear } => {
            let dir = folder_of(&store, &id)?;
            let mut said = notes::read(&dir);
            if text.is_empty() && !clear {
                match &said.note {
                    Some(note) => println!("{note}"),
                    None => println!("{id} has no note. Write one: zernel exp note {id} <text>"),
                }
                return Ok(());
            }
            said.set_note(&text.join(" "))?;
            notes::write(&dir, &said)
                .map_err(|error| anyhow!("the note could not be kept: {error}"))?;
            match &said.note {
                Some(_) => println!("Note kept for {id}."),
                None => println!("{id} has no note now."),
            }
        }
        ExpCommands::Tag { id, tags } => {
            let dir = folder_of(&store, &id)?;
            let mut said = notes::read(&dir);
            let added = said.add_tags(&tags)?;
            notes::write(&dir, &said)
                .map_err(|error| anyhow!("the tags could not be kept: {error}"))?;
            println!("{id}: {added} added. Tags: {}", said.tags.join(" "));
        }
        ExpCommands::Untag { id, tags } => {
            let dir = folder_of(&store, &id)?;
            let mut said = notes::read(&dir);
            let removed = said.remove_tags(&tags);
            notes::write(&dir, &said)
                .map_err(|error| anyhow!("the tags could not be kept: {error}"))?;
            if said.tags.is_empty() {
                println!("{id}: {removed} taken off. It has no tags now.");
            } else {
                println!("{id}: {removed} taken off. Tags: {}", said.tags.join(" "));
            }
        }
        ExpCommands::Fetch { id, path, to, json } => {
            let here = crate::remote::run::fetch(&id, &path, to.as_deref()).await?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string(&serde_json::json!({
                        "schema": SCHEMA,
                        "fetched": path,
                        "to": here.display().to_string(),
                    }))?
                );
            } else {
                println!("Fetched {path} to {}", here.display());
            }
        }
    }
    Ok(())
}

/// A metric with `places` decimals, or in powers of ten where that would
/// be a long row of digits or of zeros: a loss that grew to 1.1e194 is
/// shown so, not as 195 digits.
pub(crate) fn metric_text(value: f64, places: usize) -> String {
    let size = value.abs();
    if value.is_finite() && value != 0.0 && !(1e-4..1e9).contains(&size) {
        format!("{value:.3e}")
    } else {
        format!("{value:.places$}")
    }
}

pub(crate) fn format_duration(secs: f64) -> String {
    if secs < 60.0 {
        format!("{secs:.1}s")
    } else if secs < 3600.0 {
        format!(
            "{:.0}m {:.0}s",
            (secs / 60.0).floor(),
            (secs % 60.0).floor()
        )
    } else {
        format!(
            "{:.0}h {:.0}m",
            (secs / 3600.0).floor(),
            ((secs % 3600.0) / 60.0).floor()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_metric_far_from_one_is_shown_in_powers_of_ten() {
        assert_eq!(metric_text(0.25, 4), "0.2500");
        assert_eq!(metric_text(1.1118e194, 4), "1.112e194");
        assert_eq!(metric_text(1.5e-5, 6), "1.500e-5");
        assert_eq!(metric_text(0.0, 4), "0.0000");
        assert_eq!(metric_text(f64::NAN, 4), "NaN");
        assert_eq!(metric_text(123_456.0, 4), "123456.0000");
    }

    #[test]
    fn durations_do_not_round_up_into_the_next_unit() {
        assert_eq!(format_duration(12.34), "12.3s");
        assert_eq!(format_duration(119.0), "1m 59s");
        assert_eq!(format_duration(3599.0), "59m 59s");
        assert_eq!(format_duration(7140.0), "1h 59m");
    }
}
