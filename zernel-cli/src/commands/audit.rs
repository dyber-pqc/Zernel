// Copyright (C) 2026 Dyber, Inc. — Proprietary

//! zernel audit: experiment history, lineage and signature checks
//!
//! Shows what Zernel recorded about an experiment or a model and exports
//! the experiment history. It collects evidence for an audit. It does not
//! produce compliance reports, and the history is an ordinary SQLite file
//! that nothing protects from being changed.

use anyhow::Result;
use clap::Subcommand;

#[derive(Subcommand)]
pub enum AuditCommands {
    /// Show audit trail for an experiment or model
    Trail {
        /// Experiment or model ID
        id: String,
    },
    /// Export the experiment history
    Export {
        /// Export format (json, csv)
        #[arg(long, default_value = "json")]
        format: String,
        /// Output file
        #[arg(long, default_value = "zernel-audit-export")]
        output: String,
    },
    /// Show data lineage for a model
    Lineage {
        /// Model name:tag
        model: String,
    },
    /// Show model provenance chain
    Provenance {
        /// Model name:tag or experiment ID
        id: String,
    },
    /// List the evidence Zernel can give an auditor
    Report {
        /// The standard the audit is for. Only used as a heading
        #[arg(long, default_value = "soc2")]
        standard: String,
    },
}

pub async fn run(cmd: AuditCommands) -> Result<()> {
    match cmd {
        AuditCommands::Trail { id } => {
            println!("Audit Trail: {id}");
            println!("{}", "=".repeat(60));

            // Check experiments
            let exp_db = crate::experiments::tracker::experiments_db_path();
            if exp_db.exists() {
                let conn = rusqlite::Connection::open(&exp_db)?;

                #[allow(clippy::type_complexity)]
                let result: Result<(String, String, String, Option<String>, Option<String>, Option<f64>), _> = conn.query_row(
                    "SELECT name, status, created_at, git_commit, script, duration_secs FROM experiments WHERE id = ?1",
                    [&id],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?, row.get(5)?)),
                );

                if let Ok((name, status, created, git, script, duration)) = result {
                    println!("  Type:       experiment");
                    println!("  Name:       {name}");
                    println!("  Status:     {status}");
                    println!("  Created:    {created}");
                    println!("  Script:     {}", script.as_deref().unwrap_or("N/A"));
                    println!("  Git commit: {}", git.as_deref().unwrap_or("N/A"));
                    if let Some(d) = duration {
                        println!("  Duration:   {d:.1}s");
                    }

                    // The log, and whether its ML-DSA signature is valid
                    let log_path = crate::experiments::tracker::zernel_dir()
                        .join("experiments")
                        .join(&id)
                        .join("output.log");
                    if log_path.exists() {
                        let size = std::fs::metadata(&log_path).map(|m| m.len()).unwrap_or(0);
                        println!("  Log:        {} bytes", size);
                        println!("  Signature:  {}", describe_signature(&log_path));
                    }

                    return Ok(());
                }
            }

            println!("  ID not found in experiments. Try: zernel exp list");
        }

        AuditCommands::Export { format, output } => {
            let output_file = format!("{output}.{format}");
            println!("Exporting audit log to: {output_file}");
            println!("  Format: {format}");

            let exp_db = crate::experiments::tracker::experiments_db_path();
            if !exp_db.exists() {
                println!("  No experiment data to export.");
                return Ok(());
            }

            let conn = rusqlite::Connection::open(&exp_db)?;
            let mut stmt = conn.prepare(
                "SELECT id, name, status, created_at, git_commit, script, duration_secs FROM experiments ORDER BY created_at",
            )?;

            match format.as_str() {
                "json" => {
                    let mut records = Vec::new();
                    let mut rows = stmt.query([])?;
                    while let Some(row) = rows.next()? {
                        records.push(serde_json::json!({
                            "id": row.get::<_, String>(0)?,
                            "name": row.get::<_, String>(1)?,
                            "status": row.get::<_, String>(2)?,
                            "created_at": row.get::<_, String>(3)?,
                            "git_commit": row.get::<_, Option<String>>(4)?,
                            "script": row.get::<_, Option<String>>(5)?,
                            "duration_secs": row.get::<_, Option<f64>>(6)?,
                        }));
                    }

                    let export = serde_json::json!({
                        "zernel_audit_export": {
                            "version": "1.0",
                            "exported_at": chrono::Utc::now().to_rfc3339(),
                            "total_records": records.len(),
                            "experiments": records,
                        }
                    });

                    std::fs::write(&output_file, serde_json::to_string_pretty(&export)?)?;
                    println!("  Exported {} records to {output_file}", records.len());
                }
                "csv" => {
                    let mut csv =
                        String::from("id,name,status,created_at,git_commit,script,duration_secs\n");
                    let mut rows = stmt.query([])?;
                    let mut count = 0;
                    while let Some(row) = rows.next()? {
                        csv.push_str(&format!(
                            "{},{},{},{},{},{},{}\n",
                            row.get::<_, String>(0)?,
                            row.get::<_, String>(1)?,
                            row.get::<_, String>(2)?,
                            row.get::<_, String>(3)?,
                            row.get::<_, Option<String>>(4)?.unwrap_or_default(),
                            row.get::<_, Option<String>>(5)?.unwrap_or_default(),
                            row.get::<_, Option<f64>>(6)?
                                .map(|d| format!("{d:.1}"))
                                .unwrap_or_default(),
                        ));
                        count += 1;
                    }
                    std::fs::write(&output_file, &csv)?;
                    println!("  Exported {count} records to {output_file}");
                }
                other => {
                    println!("  Format '{other}' not yet supported. Use: json, csv");
                }
            }
        }

        AuditCommands::Lineage { model } => {
            println!("Data Lineage: {model}");
            println!("{}", "=".repeat(60));
            println!();
            println!("  Model → Training Script → Dataset → Raw Data");
            println!();

            // Check model registry
            let registry_path = crate::experiments::tracker::zernel_dir()
                .join("models")
                .join("registry.json");

            if registry_path.exists() {
                let data = std::fs::read_to_string(&registry_path)?;
                let entries: Vec<serde_json::Value> =
                    serde_json::from_str(&data).unwrap_or_default();

                let (name, tag) = model.split_once(':').unwrap_or((&model, "latest"));
                if let Some(entry) = entries
                    .iter()
                    .find(|e| e["name"].as_str() == Some(name) && e["tag"].as_str() == Some(tag))
                {
                    println!("  Model:      {name}:{tag}");
                    println!(
                        "  Source:     {}",
                        entry["source_path"].as_str().unwrap_or("N/A")
                    );
                    println!(
                        "  Git commit: {}",
                        entry["git_commit"].as_str().unwrap_or("N/A")
                    );
                    println!(
                        "  Saved at:   {}",
                        entry["saved_at"].as_str().unwrap_or("N/A")
                    );
                    println!(
                        "  Size:       {} bytes",
                        entry["size_bytes"].as_u64().unwrap_or(0)
                    );
                } else {
                    println!("  Model not found: {model}");
                }
            }

            println!();
            println!("  Full lineage tracking requires:");
            println!("  1. zernel run train.py  (records script + git commit)");
            println!("  2. zernel model save    (links model to experiment)");
            println!("  3. zernel pqc sign      (ML-DSA signature of the model)");
        }

        AuditCommands::Provenance { id } => {
            println!("Model Provenance: {id}");
            println!("{}", "=".repeat(60));
            println!();
            println!("  This command does not check anything yet. A provenance record is");
            println!("  made of what these commands write:");
            println!("    1. Training script and git commit: zernel run");
            println!("    2. Environment: zernel env snapshot");
            println!("    3. Model checkpoint: zernel model save");
            println!("    4. ML-DSA signature of the checkpoint: zernel pqc sign");
            println!();
            println!("  To check a signature: zernel pqc verify <model-path>");
        }

        AuditCommands::Report { standard } => {
            // This used to print a fixed text headed "Compliance Report",
            // with controls Zernel does not have. See docs/pqc-audit.md.
            println!("Evidence for an audit ({})", standard.to_uppercase());
            println!("{}", "=".repeat(60));
            println!();
            println!("  Zernel does not produce compliance reports. Whether a standard is");
            println!("  met is for an auditor to decide. These commands give an auditor");
            println!("  what Zernel has recorded or can measure:");
            println!();
            println!("    zernel audit export --format json   the experiment history");
            println!("    zernel audit trail <experiment>     one experiment, and whether");
            println!("                                        the signature of its log is valid");
            println!("    zernel pqc verify <model>           whether a model is what was signed");
            println!("    zernel pqc status                   the algorithms this system provides");
            println!("    zernel secure scan                  the hardening state of this machine");
        }
    }
    Ok(())
}

/// One line on the ML-DSA signature of `path`: valid and by which key,
/// not valid and why, or none.
fn describe_signature(path: &std::path::Path) -> String {
    if !crate::pqc::sign::signature_path(path).exists() {
        return format!("none (sign with: zernel pqc sign {})", path.display());
    }
    match crate::commands::pqc::check_signature(path) {
        Ok((name, verified)) => format!("valid, {} by key '{name}'", verified.algorithm),
        Err(error) => format!("NOT valid: {error}"),
    }
}
