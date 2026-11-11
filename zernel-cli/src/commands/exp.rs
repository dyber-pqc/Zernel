// Copyright (C) 2026 Dyber, Inc. — Proprietary

use crate::experiments::compare;
use crate::experiments::report::{self, ListReport, Run, ShowReport, SCHEMA};
use crate::experiments::store::ExperimentStore;
use crate::experiments::tracker;
use anyhow::Result;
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
}

pub async fn run(cmd: ExpCommands) -> Result<()> {
    let db_path = tracker::experiments_db_path();
    let store = ExperimentStore::open(&db_path)?;

    match cmd {
        ExpCommands::List { limit, json } => {
            let experiments = store.list(limit)?;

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
                println!("No experiments yet. Run `zernel run <script>` to create one.");
                return Ok(());
            }

            let header = format!(
                "{:<28} {:<24} {:<11} {:>10} {:>10} {:>10}",
                "ID", "Name", "Status", "Loss", "Acc", "Duration"
            );
            println!("{header}");
            println!("{}", "-".repeat(96));

            for exp in &experiments {
                let loss = exp
                    .metrics
                    .get("loss")
                    .map(|v| format!("{v:.4}"))
                    .unwrap_or_else(|| "-".into());
                let acc = exp
                    .metrics
                    .get("accuracy")
                    .map(|v| format!("{v:.4}"))
                    .unwrap_or_else(|| "-".into());
                let duration = exp
                    .duration_secs
                    .map(format_duration)
                    .unwrap_or_else(|| "-".into());
                let state = report::state(exp, &tracker::experiment_dir(&exp.id));

                println!(
                    "{:<28} {:<24} {:<11} {:>10} {:>10} {}",
                    exp.id, exp.name, state, loss, acc, duration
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
                    println!("    {k}: {v:.6}");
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
    }
    Ok(())
}

fn format_duration(secs: f64) -> String {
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
    fn durations_do_not_round_up_into_the_next_unit() {
        assert_eq!(format_duration(12.34), "12.3s");
        assert_eq!(format_duration(119.0), "1m 59s");
        assert_eq!(format_duration(3599.0), "59m 59s");
        assert_eq!(format_duration(7140.0), "1h 59m");
    }
}
