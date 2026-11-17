// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! `zernel machine`: the machines of ~/.ssh/config, for `zernel run --on`.
//! See crate::remote.

use crate::remote::config::{self, Entry};
use crate::remote::kex;
use crate::remote::machines::{self, Checked, SCHEMA};
use anyhow::{bail, Result};
use clap::Subcommand;
use serde_json::json;

#[derive(Subcommand)]
pub enum MachineCommands {
    /// List the machines of your SSH settings, with what the last check found
    List {
        /// Print JSON for other programs to read
        #[arg(long)]
        json: bool,
    },
    /// Add a machine to your SSH settings (~/.ssh/config)
    Add {
        /// The name to reach it by
        name: String,
        /// Its host name or address
        #[arg(long)]
        host: String,
        /// The user to log in as
        #[arg(long)]
        user: Option<String>,
        #[arg(long)]
        port: Option<u16>,
        /// The private key to log in with, when it is not one ssh tries anyway
        #[arg(long, value_name = "FILE")]
        identity: Option<String>,
        /// A host to go through, as ssh -J takes it
        #[arg(long, value_name = "HOST")]
        jump: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Log in to a machine and look at it: the key exchange, Python, GPUs
    Check {
        name: String,
        #[arg(long)]
        json: bool,
    },
    /// Show the host key a machine offers, without logging in or trusting it
    HostKey {
        name: String,
        #[arg(long)]
        json: bool,
    },
    /// Trust a machine's host key, once its fingerprint is checked with whoever runs it
    Trust {
        name: String,
        /// The fingerprint that was checked, SHA256:...
        #[arg(long)]
        fingerprint: String,
        #[arg(long)]
        json: bool,
    },
    /// Set the Python that runs on a machine start with
    Set {
        name: String,
        /// A command or a path there, such as python3 or ~/venvs/train/bin/python
        #[arg(long)]
        python: String,
    },
}

fn when(checked: &Checked) -> String {
    let Some(at) = checked.at else {
        return String::new();
    };
    let minutes = (chrono::Utc::now() - at).num_minutes();
    match minutes {
        m if m < 1 => "checked just now".into(),
        1 => "checked a minute ago".into(),
        m if m < 120 => format!("checked {m} minutes ago"),
        m if m < 48 * 60 => format!("checked {} hours ago", m / 60),
        m => format!("checked {} days ago", m / (24 * 60)),
    }
}

/// What a check found, in a few lines for a terminal.
fn print_checked(name: &str, checked: &Checked) {
    if !checked.reachable || checked.problem.is_some() {
        println!("{name}: not usable");
        if let Some(problem) = &checked.problem {
            println!("  {problem}");
        }
        if let Some(key) = &checked.host_key {
            println!("  Host key offered: {key}");
        }
        return;
    }
    println!("{name}: reachable");
    match &checked.kex {
        Some(name) => println!("  Key exchange: {}", kex::describe(name)),
        None => println!("  Key exchange: not read"),
    }
    if let Some(key) = &checked.host_key {
        println!("  Host key:     {key}");
    }
    if let Some(os) = checked.os.as_ref().or(checked.system.as_ref()) {
        println!("  System:       {os}");
    }
    match (&checked.python_version, checked.python_missing) {
        (_, true) => {
            println!("  Python:       not found (zernel machine set {name} --python <path>)")
        }
        (Some(version), _) => println!("  Python:       {version}"),
        _ => {}
    }
    if let Some(cpus) = checked.cpus {
        println!("  Processors:   {cpus}");
    }
    if let Some(memory) = checked.memory_mib {
        println!("  Memory:       {:.1} GiB", memory as f64 / 1024.0);
    }
    if checked.gpus.is_empty() {
        println!("  GPUs:         none seen (no nvidia-smi, or no NVIDIA GPU)");
    } else {
        for gpu in &checked.gpus {
            println!("  GPU:          {gpu}");
        }
    }
    println!(
        "  Copying:      {}",
        if checked.rsync {
            "rsync (only what changed)"
        } else {
            "tar (the whole folder each time; install rsync there to send only changes)"
        }
    );
}

pub async fn run(cmd: MachineCommands) -> Result<()> {
    match cmd {
        MachineCommands::List { json } => {
            let machines = machines::list().await;
            if json {
                println!(
                    "{}",
                    serde_json::to_string(&json!({
                        "schema": SCHEMA,
                        "config": config::config_path().display().to_string(),
                        "machines": machines,
                    }))?
                );
                return Ok(());
            }
            if machines.is_empty() {
                println!(
                    "No machines in {} yet. Add one: zernel machine add <name> --host <address> --user <user>",
                    config::config_path().display()
                );
                return Ok(());
            }
            for machine in machines {
                let address = machine.address.clone().unwrap_or_else(|| "?".into());
                let state = match &machine.checked {
                    None => "not checked yet".to_string(),
                    Some(checked) if checked.problem.is_some() || !checked.reachable => {
                        format!(
                            "not usable ({}), {}",
                            checked.problem_code.as_deref().unwrap_or("other"),
                            when(checked)
                        )
                    }
                    Some(checked) => {
                        let mut parts = Vec::new();
                        if let Some(label) = &machine.kex_label {
                            parts.push(label.clone());
                        }
                        if let Some(python) = &checked.python_version {
                            parts.push(format!("Python {python}"));
                        }
                        match checked.gpus.len() {
                            0 => {}
                            1 => parts.push("1 GPU".into()),
                            n => parts.push(format!("{n} GPUs")),
                        }
                        parts.push(when(checked));
                        parts.join(", ")
                    }
                };
                println!("{:<20} {:<32} {state}", machine.name, address);
            }
            Ok(())
        }
        MachineCommands::Add {
            name,
            host,
            user,
            port,
            identity,
            jump,
            json,
        } => {
            let path = config::add(&Entry {
                name: name.clone(),
                host,
                user,
                port,
                identity,
                jump,
            })?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string(
                        &json!({"schema": SCHEMA, "added": name, "config": path.display().to_string()})
                    )?
                );
            } else {
                println!("Added {name} to {}.", path.display());
                println!("Next: zernel machine check {name}");
            }
            Ok(())
        }
        MachineCommands::Check { name, json } => {
            let checked = tokio::time::timeout(machines::CHECK_TIME, machines::check(&name))
                .await
                .map_err(|_| {
                    anyhow::anyhow!(
                        "{name} did not answer within {} seconds",
                        machines::CHECK_TIME.as_secs()
                    )
                })??;
            if json {
                let machine = machines::describe(&name).await;
                println!(
                    "{}",
                    serde_json::to_string(&json!({"schema": SCHEMA, "machine": machine}))?
                );
            } else {
                print_checked(&name, &checked);
            }
            Ok(())
        }
        MachineCommands::HostKey { name, json } => {
            let report = machines::host_key(&name).await?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string(&json!({"schema": SCHEMA, "host_key": report}))?
                );
            } else {
                println!("{} ({}) offers this host key:", report.name, report.address);
                println!("  {} ({})", report.key.fingerprint, report.key.kind);
                if report.known {
                    println!("ssh knows a key for it already.");
                } else {
                    println!(
                        "Check it with whoever runs the machine (on the machine: ssh-keygen -l -f /etc/ssh/ssh_host_{}_key.pub), then:",
                        report.key.kind.to_ascii_lowercase()
                    );
                    println!(
                        "  zernel machine trust {} --fingerprint {}",
                        report.name, report.key.fingerprint
                    );
                }
            }
            Ok(())
        }
        MachineCommands::Trust {
            name,
            fingerprint,
            json,
        } => {
            if !fingerprint.trim().starts_with("SHA256:") {
                bail!("a fingerprint starts with SHA256:, as ssh shows them");
            }
            let key = machines::trust(&name, &fingerprint).await?;
            if json {
                println!(
                    "{}",
                    serde_json::to_string(&json!({"schema": SCHEMA, "trusted": key}))?
                );
            } else {
                println!(
                    "Trusted the {} host key {} of {name}. It is in ~/.ssh/known_hosts.",
                    key.kind, key.fingerprint
                );
            }
            Ok(())
        }
        MachineCommands::Set { name, python } => {
            machines::set_python(&name, &python)?;
            println!("Runs on {name} start with {python}.");
            Ok(())
        }
    }
}
