// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! zernel data: looking at datasets and preparing them.

use crate::datasets::profile::{self, thousands};
use crate::datasets::{readspeed, rows, split};
use anyhow::{Context, Result};
use clap::Subcommand;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Subcommand)]
pub enum DataCommands {
    /// Summarise a dataset: columns, kinds, missing values, copies of rows
    Profile {
        /// A .csv, .tsv, .jsonl, .ndjson or .parquet file, or a folder to count
        path: String,
        /// Print JSON for other programs to read (one file only)
        #[arg(long)]
        json: bool,
        /// With a file: how many rows to show as they are
        #[arg(long, default_value_t = profile::DEFAULT_PREVIEW_ROWS)]
        rows: usize,
        /// The first line of the file is data, not column names
        #[arg(long)]
        no_header: bool,
    },
    /// Show the rows of a dataset, a page at a time
    Rows {
        /// A .csv, .tsv, .jsonl, .ndjson or .parquet file
        path: String,
        /// The first row to show. The first row of the file is 0
        #[arg(long, default_value_t = 0)]
        from: u64,
        /// How many rows to show, 1000 at most
        #[arg(long, default_value_t = rows::DEFAULT_COUNT)]
        count: usize,
        /// Print JSON for other programs to read
        #[arg(long)]
        json: bool,
        /// The first line of the file is data, not column names
        #[arg(long)]
        no_header: bool,
    },
    /// Split a data file into train, validation and test files. The file
    /// itself is not changed
    Split {
        /// A .csv, .tsv, .jsonl or .ndjson file
        path: String,
        /// Share of the rows for training
        #[arg(long, default_value = "0.8")]
        train: f64,
        /// Share of the rows for validation. The rest is the test part
        #[arg(long, default_value = "0.1")]
        val: f64,
        /// The same seed gives the same split
        #[arg(long, default_value = "42")]
        seed: u64,
        /// Folder for the new files. Without it: beside the file
        #[arg(long)]
        out: Option<PathBuf>,
        /// Replace files from an earlier split
        #[arg(long)]
        force: bool,
        /// The first line of the file is data, not column names
        #[arg(long)]
        no_header: bool,
    },
    /// Cache dataset to fast storage
    Cache {
        /// Source path
        source: String,
        /// Destination (fast storage)
        #[arg(long)]
        to: String,
    },
    /// Deal the rows of a data file out to a number of files of equal
    /// size. The file itself is not changed
    Shard {
        /// A .csv, .tsv, .jsonl or .ndjson file
        path: String,
        /// Number of shards
        #[arg(long, default_value = "8")]
        shards: u32,
        /// Deal the rows in an order that depends on this seed. Without
        /// it: row by row in turn
        #[arg(long)]
        seed: Option<u64>,
        /// Folder for the new files. Without it: beside the file
        #[arg(long)]
        out: Option<PathBuf>,
        /// Replace files from an earlier run
        #[arg(long)]
        force: bool,
        /// The first line of the file is data, not column names
        #[arg(long)]
        no_header: bool,
    },
    /// Measure how fast the files under a path can be read
    Benchmark {
        /// A file, or a folder whose files are all read once
        #[arg(default_value = ".")]
        path: String,
        /// How many files are read at the same time
        #[arg(long, default_value = "1")]
        threads: usize,
    },
    /// Serve a dataset over HTTP, for example to the other machines of a training run
    Serve {
        /// Path to dataset
        path: String,
        /// Port to serve on
        #[arg(long, default_value = "8888")]
        port: u16,
        /// Address to listen on. There is no sign-in: listen on another
        /// address than 127.0.0.1 only on a network you trust, and allow the
        /// port with: sudo zernel secure firewall allow <port> --from <network>
        #[arg(long, default_value = "127.0.0.1")]
        listen: std::net::IpAddr,
    },
}

pub async fn run(cmd: DataCommands) -> Result<()> {
    match cmd {
        DataCommands::Profile {
            path,
            json,
            rows,
            no_header,
        } => {
            let p = Path::new(&path);
            if !p.exists() {
                anyhow::bail!("path not found: {path}");
            }

            if p.is_file() {
                if profile::Format::of(p).is_some() {
                    let summary = profile::profile(p, rows, !no_header)?;
                    if json {
                        println!("{}", serde_json::to_string(&summary)?);
                    } else {
                        print!("{}", profile::to_text(&summary));
                    }
                    return Ok(());
                }
                if json {
                    anyhow::bail!(
                        "{path} is not a kind of file this reads. It reads .csv, .tsv, .jsonl, .ndjson and .parquet."
                    );
                }
                let size = p.metadata()?.len();
                let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
                println!("Dataset Profile: {path}");
                println!("{}", "=".repeat(60));
                println!("  Type:     file ({ext})");
                println!("  Size:     {}", format_size(size));
                println!("  Summaries are made of .csv, .tsv, .jsonl, .ndjson and .parquet files.");
            } else {
                if json {
                    anyhow::bail!("--json summarises one file, and {path} is a folder");
                }
                println!("Dataset Profile: {path}");
                println!("{}", "=".repeat(60));

                // Directory — count files and total size
                let mut total_size = 0u64;
                let mut file_count = 0u64;
                let mut ext_counts: std::collections::HashMap<String, u64> =
                    std::collections::HashMap::new();

                fn walk(
                    dir: &Path,
                    size: &mut u64,
                    count: &mut u64,
                    exts: &mut std::collections::HashMap<String, u64>,
                ) {
                    if let Ok(entries) = std::fs::read_dir(dir) {
                        for entry in entries.flatten() {
                            let Some(ft) = entry.file_type().ok() else {
                                continue;
                            };
                            if ft.is_file() {
                                *size += entry.metadata().map(|m| m.len()).unwrap_or(0);
                                *count += 1;
                                let ext = entry
                                    .path()
                                    .extension()
                                    .map(|e| e.to_string_lossy().to_string())
                                    .unwrap_or_else(|| "other".into());
                                *exts.entry(ext).or_default() += 1;
                            } else if ft.is_dir() {
                                walk(&entry.path(), size, count, exts);
                            }
                        }
                    }
                }

                walk(p, &mut total_size, &mut file_count, &mut ext_counts);

                println!("  Type:     directory");
                println!("  Files:    {file_count}");
                println!("  Size:     {}", format_size(total_size));
                println!("  Extensions:");
                let mut sorted: Vec<_> = ext_counts.iter().collect();
                sorted.sort_by(|a, b| b.1.cmp(a.1));
                for (ext, count) in sorted.iter().take(10) {
                    println!("    .{ext}: {count} files");
                }
            }
        }

        DataCommands::Rows {
            path,
            from,
            count,
            json,
            no_header,
        } => {
            let p = Path::new(&path);
            if p.is_dir() {
                anyhow::bail!("{path} is a folder. Rows are shown of one data file.");
            }
            if !p.exists() {
                anyhow::bail!("path not found: {path}");
            }
            let page = rows::page(p, from, count, !no_header)?;
            if json {
                println!("{}", serde_json::to_string(&page)?);
            } else {
                print!("{}", rows::to_text(&page));
            }
        }

        DataCommands::Split {
            path,
            train,
            val,
            seed,
            out,
            force,
            no_header,
        } => {
            let target = split::Target {
                out,
                force,
                no_header,
            };
            let parts = split::split(Path::new(&path), train, val, seed, &target)?;
            let rows: u64 = parts.iter().map(|p| p.rows).sum();
            println!(
                "Split {path}: {} {}, seed {seed}",
                thousands(rows),
                if rows == 1 { "row" } else { "rows" }
            );
            print!("{}", parts_text(&parts));
            println!("{path} itself was not changed.");
        }

        DataCommands::Cache { source, to } => {
            println!("Caching {source} to {to}");
            let status = Command::new("rsync")
                .args(["-avh", "--progress", &source, &to])
                .status()
                .with_context(|| "rsync not found")?;
            if status.success() {
                println!("Cache complete.");
            }
        }

        DataCommands::Shard {
            path,
            shards,
            seed,
            out,
            force,
            no_header,
        } => {
            let target = split::Target {
                out,
                force,
                no_header,
            };
            let parts = split::shard(Path::new(&path), shards, seed, &target)?;
            let rows: u64 = parts.iter().map(|p| p.rows).sum();
            println!(
                "Sharded {path}: {} {} into {} {}{}",
                thousands(rows),
                if rows == 1 { "row" } else { "rows" },
                parts.len(),
                if parts.len() == 1 { "file" } else { "files" },
                match seed {
                    Some(seed) => format!(", seed {seed}"),
                    None => ", row by row in turn".to_string(),
                }
            );
            print!("{}", parts_text(&parts));
            println!("{path} itself was not changed.");
        }

        DataCommands::Benchmark { path, threads } => {
            println!("Reading speed: {path}");
            let speed = readspeed::measure(Path::new(&path), threads)?;
            print!("{}", speed_text(&speed));
            if speed.files == 0 {
                anyhow::bail!("None of the files under {path} could be read.");
            }
        }

        DataCommands::Serve { path, port, listen } => {
            let addr = std::net::SocketAddr::new(listen, port);
            println!("Serving dataset at {path} on {addr}...");
            println!("URL: http://{addr}");
            if !listen.to_canonical().is_loopback() {
                println!("There is no sign-in: everyone who can reach {addr} can read {path}.");
            }
            let status = crate::python::command()
                .args([
                    "-m",
                    "http.server",
                    &port.to_string(),
                    "--bind",
                    &listen.to_string(),
                    "--directory",
                    &path,
                ])
                .status()?;
            let _ = status;
        }
    }
    Ok(())
}

/// One line for each file a split or a sharding wrote.
fn parts_text(parts: &[split::Part]) -> String {
    let name_width = parts.iter().map(|p| p.name.len()).max().unwrap_or(0);
    let counts: Vec<String> = parts.iter().map(|p| thousands(p.rows)).collect();
    let count_width = counts.iter().map(String::len).max().unwrap_or(0);
    let mut out = String::new();
    for (part, count) in parts.iter().zip(&counts) {
        out.push_str(&format!(
            "  {:<name_width$}  {:>count_width$} {}  {}\n",
            part.name,
            count,
            if part.rows == 1 { "row " } else { "rows" },
            part.path.display()
        ));
    }
    out
}

fn speed_text(speed: &readspeed::ReadSpeed) -> String {
    let mut out = String::new();
    out.push_str(&format!("  Files:    {}", thousands(speed.files)));
    if speed.unreadable > 0 {
        out.push_str(&format!(
            " ({} could not be read)",
            thousands(speed.unreadable)
        ));
    }
    out.push('\n');
    out.push_str(&format!("  Size:     {}\n", format_size(speed.bytes)));
    out.push_str(&format!("  Readers:  {} at a time\n", speed.threads));
    out.push_str(&format!("  Time:     {:.3} s\n", speed.seconds));
    if let (Some(megabytes), Some(files)) = (speed.megabytes_per_second(), speed.files_per_second())
    {
        out.push_str(&format!(
            "  Speed:    {megabytes:.1} MB/s, {files:.0} files/s\n"
        ));
    }
    out.push_str(
        "  A file read a moment ago comes from memory, not from the disk.\n  \
         The first run after the machine starts is the one that shows the disk.\n",
    );
    out
}

fn format_size(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else if bytes < 1024 * 1024 * 1024 {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    } else {
        format!("{:.2} GB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
    }
}
