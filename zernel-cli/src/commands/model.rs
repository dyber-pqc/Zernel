// Copyright (C) 2026 Dyber, Inc. — Proprietary

use super::model_origin::{self, KnownKey, Origin, RunOrigin, Signing};
use crate::experiments::store::ExperimentStore;
use crate::experiments::{context, process, tracker};
use crate::pqc::{keys, ossl, sign};
use crate::validation;
use anyhow::{anyhow, bail, Context, Result};
use chrono::Utc;
use clap::Subcommand;
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::{Path, PathBuf};

/// How many of the newest runs are looked at for the one that wrote a
/// checkpoint.
const RUNS_LOOKED_AT: usize = 500;

#[derive(Subcommand)]
pub enum ModelCommands {
    /// Save a model checkpoint to the registry
    Save {
        /// Path to the checkpoint directory or file
        path: String,
        /// Model name
        #[arg(long)]
        name: Option<String>,
        /// Tag (e.g., production, staging)
        #[arg(long)]
        tag: Option<String>,
        /// The run that wrote it. Without this, the run is looked for
        #[arg(long, value_name = "ID")]
        run: Option<String>,
        /// Name of the key to sign with. Without this, the key `default` where there is one
        #[arg(long)]
        key: Option<String>,
        /// Save without a signature
        #[arg(long, conflicts_with = "key")]
        no_sign: bool,
    },
    /// List models in the registry
    List {
        /// Print JSON for other programs to read
        #[arg(long)]
        json: bool,
    },
    /// Sign a saved model with ML-DSA, its origin inside what is signed
    Sign {
        /// Model name:tag
        model: String,
        /// Name of the key to sign with
        #[arg(long, default_value = "default")]
        key: String,
        /// Put this signature in the place of one another key made
        #[arg(long)]
        replace: bool,
    },
    /// Check the signature of a saved model. Fails unless it is valid
    Verify {
        /// Model name:tag
        model: String,
        /// The signer's public key file. Without it, the key store is searched
        #[arg(long = "pub", value_name = "FILE")]
        public: Option<PathBuf>,
        /// Print JSON for other programs to read
        #[arg(long)]
        json: bool,
    },
    /// Deploy a model for inference
    Deploy {
        /// Model name:tag
        model: String,
        /// Deployment target (local, docker, sagemaker)
        #[arg(long, default_value = "local")]
        target: String,
        /// Port for inference server
        #[arg(long, default_value = "8080")]
        port: u16,
        /// Docker registry to push to (for --target docker)
        #[arg(long)]
        registry: Option<String>,
        /// AWS region (for --target sagemaker)
        #[arg(long, default_value = "us-east-1")]
        region: String,
        /// SageMaker instance type
        #[arg(long, default_value = "ml.g5.xlarge")]
        instance_type: String,
    },
}

#[derive(Debug, Serialize, Deserialize)]
struct ModelEntry {
    name: String,
    version: String,
    tag: String,
    source_path: String,
    saved_at: String,
    git_commit: Option<String>,
    size_bytes: u64,
    /// Where it came from, as noted when it was saved. Models saved
    /// before this was noted have none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    origin: Option<Origin>,
    /// One hash of the files as they were saved (`sign::Content::digest`).
    /// The origin describes those files and no others, so a model is
    /// signed with its origin only while it still has this digest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    content_sha256: Option<String>,
}

fn registry_dir() -> PathBuf {
    let dir = dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".zernel")
        .join("models");
    std::fs::create_dir_all(&dir).ok();
    dir
}

fn registry_file() -> PathBuf {
    registry_dir().join("registry.json")
}

/// True when a registry was ever written. Unlike `registry_dir`, this
/// makes no folder.
fn registry_exists() -> bool {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".zernel")
        .join("models")
        .join("registry.json")
        .is_file()
}

fn load_registry() -> Vec<ModelEntry> {
    let path = registry_file();
    if path.exists() {
        let data = std::fs::read_to_string(&path).unwrap_or_default();
        serde_json::from_str(&data).unwrap_or_default()
    } else {
        Vec::new()
    }
}

fn save_registry(entries: &[ModelEntry]) -> Result<()> {
    let data = serde_json::to_string_pretty(entries)?;
    std::fs::write(registry_file(), data)?;
    Ok(())
}

fn dir_size(path: &Path) -> u64 {
    if path.is_file() {
        return path.metadata().map(|m| m.len()).unwrap_or(0);
    }
    walkdir(path)
}

fn walkdir(path: &Path) -> u64 {
    let mut total = 0u64;
    if let Ok(entries) = std::fs::read_dir(path) {
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_file() {
                total += entry.metadata().map(|m| m.len()).unwrap_or(0);
            } else if ft.is_dir() {
                total += walkdir(&entry.path());
            }
        }
    }
    total
}

fn format_size(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else if bytes < 1024 * 1024 * 1024 {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    } else {
        format!("{:.1} GB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
    }
}

/// The run that wrote `source`: the one named, or the one found.
///
/// The number says how many runs fit when more than one did and none
/// could be chosen.
fn run_of(source: &Path, named: Option<&str>) -> Result<(Option<RunOrigin>, usize)> {
    let folder_of = |id: &str| tracker::experiment_dir(id);
    if let Some(id) = named {
        if !tracker::is_experiment_id(id) {
            bail!("'{id}' is not the id of a run. List them with: zernel exp list");
        }
        let store = ExperimentStore::open(&tracker::experiments_db_path())?;
        let exp = store.get(id)?.ok_or_else(|| {
            anyhow!("there is no run {id} in your records. List them with: zernel exp list")
        })?;
        let dir = folder_of(&exp.id);
        return Ok((
            Some(RunOrigin::of(
                &exp,
                &dir,
                context::read(&dir).as_ref(),
                "named",
            )),
            0,
        ));
    }
    // Records that cannot be read mean no run is named, not that the
    // model cannot be saved.
    let Ok(store) = ExperimentStore::open(&tracker::experiments_db_path()) else {
        return Ok((None, 0));
    };
    let runs = store.list(RUNS_LOOKED_AT).unwrap_or_default();
    let found = model_origin::find_run(
        source,
        &runs,
        |exp| context::read(&folder_of(&exp.id)),
        |exp| process::alive(&folder_of(&exp.id)),
        Utc::now(),
    );
    Ok(match found {
        model_origin::Found::One(exp, context) => (
            Some(RunOrigin::of(
                exp,
                &folder_of(&exp.id),
                Some(&context),
                "found",
            )),
            0,
        ),
        model_origin::Found::None => (None, 0),
        model_origin::Found::Several(count) => (None, count),
    })
}

/// The entry of `model` (name:tag, the tag `latest` when none is given)
/// and the folder its files are in.
fn saved(model: &str) -> Result<(ModelEntry, PathBuf)> {
    let (name, tag) = model.split_once(':').unwrap_or((model, "latest"));
    validation::validate_name(name)?;
    validation::validate_tag(tag)?;
    let entry = load_registry()
        .into_iter()
        .find(|e| e.name == name && e.tag == tag)
        .ok_or_else(|| {
            anyhow!("there is no saved model {name}:{tag}. List them with: zernel model list")
        })?;
    Ok((entry, registry_dir().join(name).join(tag)))
}

/// Checks the signature of a saved model, as `zernel model verify` does.
/// `public` is a public key file to check against instead of the key store.
fn check(model: &str, public: Option<&Path>) -> Result<model_origin::Report> {
    let (entry, folder) = saved(model)?;
    let label = format!("{}:{}", entry.name, entry.tag);
    let runs = ExperimentStore::open(&tracker::experiments_db_path()).ok();
    model_origin::check_model(
        &label,
        &folder,
        entry.origin.as_ref(),
        &super::pqc::store(),
        public,
        |id| {
            tracker::is_experiment_id(id)
                && runs
                    .as_ref()
                    .is_some_and(|store| matches!(store.get(id), Ok(Some(_))))
        },
    )
}

/// The saved models in words, for `zernel mcp`. Nothing is checked: a
/// signature is named here, and `check_in_words` checks it.
pub(crate) fn list_in_words() -> String {
    // Asked without the folder being made: this only reads.
    let registry = if registry_exists() {
        load_registry()
    } else {
        Vec::new()
    };
    if registry.is_empty() {
        return "No models are saved on this machine. `zernel model save <path>` saves one, and Save a Model in ML Studio does the same.".into();
    }
    let known = model_origin::known_keys(&super::pqc::store());
    let mut out = format!(
        "{} saved model{}, as the registry on this machine lists them. Signatures are named, not checked: check_model checks one.\n",
        registry.len(),
        if registry.len() == 1 { "" } else { "s" }
    );
    for entry in &registry {
        let folder = registry_dir().join(&entry.name).join(&entry.tag);
        let signed = match model_origin::signature_note(&folder, &known) {
            Some(note) => format!(
                "signature names {} ({})",
                note.key_name
                    .map(|name| format!("the key '{name}'"))
                    .unwrap_or_else(|| "a key that is not in the key store".into()),
                note.algorithm
            ),
            None => "not signed".into(),
        };
        let run = entry
            .origin
            .as_ref()
            .and_then(|origin| origin.run.as_ref())
            .map(|run| format!(", from run {} \"{}\"", run.id, run.name))
            .unwrap_or_else(|| ", no run on record".into());
        out.push_str(&format!(
            "- {}:{} (version {}), saved {}, {}{run}, {}\n",
            entry.name,
            entry.tag,
            entry.version,
            entry.saved_at.get(..19).unwrap_or(&entry.saved_at),
            format_size(entry.size_bytes),
            signed,
        ));
    }
    out
}

/// What checking a saved model finds, in words, for `zernel mcp`.
pub(crate) fn check_in_words(model: &str) -> Result<String> {
    if !registry_exists() {
        bail!("no models are saved on this machine, so there is no {model} to check");
    }
    let report = check(model, None)?;
    Ok(report_lines(&report).join("\n"))
}

/// What `zernel model verify` prints.
fn print_report(report: &model_origin::Report) {
    for line in report_lines(report) {
        println!("{line}");
    }
}

/// The finding of a check, line by line.
fn report_lines(report: &model_origin::Report) -> Vec<String> {
    let mut lines = Vec::new();
    let verdict = match report.state {
        "valid" => "VALID",
        "changed" => "CHANGED",
        "invalid" => "NOT VALID",
        "unknown_signer" => "UNKNOWN SIGNER",
        "unsigned" => "NOT SIGNED",
        _ => "NOT CHECKED",
    };
    lines.push(format!("{verdict}: {}", report.model));
    lines.push(format!("  {}", report.message));
    for problem in report.problems.iter().take(20) {
        lines.push(format!("    {problem}"));
    }
    if report.problems.len() > 20 {
        lines.push(format!("    and {} more", report.problems.len() - 20));
    }
    if let Some(signature) = &report.signature {
        let who = match &signature.key_name {
            Some(name) if signature.own_key => format!("key '{name}', a key of your own"),
            Some(name) => format!("key '{name}'"),
            None => "a key that is not in your key store".to_string(),
        };
        lines.push(format!(
            "  Signed by: {who} ({}, id {})",
            signature.algorithm,
            keys::short(&signature.key_id)
        ));
        if let Some(signed_at) = &signature.signed_at {
            lines.push(format!(
                "  Signed at: {signed_at} (as stated by the signer)"
            ));
        }
        if let Some(files) = signature.files {
            lines.push(format!("  Files:     {files}"));
        }
    }
    lines.push(format!("  Folder:    {}", report.path));
    match &report.origin {
        Some(origin) => {
            if report.origin_signed {
                lines.push("  Origin, as stated by the signer:".into());
            } else {
                lines.push(
                    "  Origin, as noted on this machine when it was saved (not signed):".into(),
                );
            }
            for line in model_origin::origin_lines(origin, report.run_known_here) {
                lines.push(format!("    {line}"));
            }
        }
        None if report.origin_signed => {
            lines.push("  Origin: the signature states none. It covers the files only.".into());
        }
        None => {}
    }
    if report.state == "unsigned" {
        lines.push(format!(
            "  Sign it with: zernel model sign {}",
            report.model
        ));
    }
    lines
}

pub async fn run(cmd: ModelCommands) -> Result<()> {
    match cmd {
        ModelCommands::Save {
            path,
            name,
            tag,
            run,
            key,
            no_sign,
        } => {
            let source = Path::new(&path);
            if !source.exists() {
                anyhow::bail!("path does not exist: {path}");
            }

            let model_name = name.unwrap_or_else(|| {
                source
                    .file_name()
                    .map(|s| s.to_string_lossy().to_string())
                    .unwrap_or_else(|| "unnamed".into())
            });
            let model_tag = tag.unwrap_or_else(|| "latest".into());

            // Validate name and tag to prevent path traversal
            validation::validate_name(&model_name)?;
            validation::validate_tag(&model_tag)?;

            let git_commit = std::process::Command::new("git")
                .args(["rev-parse", "--short", "HEAD"])
                .output()
                .ok()
                .and_then(|o| {
                    if o.status.success() {
                        Some(String::from_utf8_lossy(&o.stdout).trim().to_string())
                    } else {
                        None
                    }
                });

            let size = dir_size(source);
            let label = format!("{model_name}:{model_tag}");

            // Settled before anything is written: a key that was asked
            // for and cannot be used must not leave a model saved without
            // the signature its owner expects.
            let key_store = super::pqc::store();
            let signing = model_origin::signing_for(&key_store, key.as_deref(), no_sign)?;
            let (run_origin, runs_fitting) = run_of(source, run.as_deref())?;

            let dest = registry_dir().join(&model_name).join(&model_tag);
            if let (Ok(from), Ok(to)) =
                (std::fs::canonicalize(source), std::fs::canonicalize(&dest))
            {
                if from.starts_with(&to) || to.starts_with(&from) {
                    bail!("{path} is where {label} is kept. Save from the folder your training wrote to.");
                }
            }

            // Copied to the side first, then put in place: what was saved
            // under this name and tag before stays whole until the new
            // copy is complete, and none of its files is left among the
            // new ones. Its signature goes with it: it was for those files.
            let staging =
                dest.with_file_name(format!(".{model_tag}.saving-{}", std::process::id()));
            if staging.exists() {
                std::fs::remove_dir_all(&staging)?;
            }
            std::fs::create_dir_all(&staging)?;
            let copied = if source.is_file() {
                source
                    .file_name()
                    .ok_or_else(|| anyhow!("source path has no filename"))
                    .and_then(|fname| {
                        std::fs::copy(source, staging.join(fname))
                            .map(|_| ())
                            .with_context(|| format!("failed to copy {path}"))
                    })
            } else {
                copy_dir_recursive(source, &staging)
            };
            if let Err(error) = copied {
                let _ = std::fs::remove_dir_all(&staging);
                return Err(error);
            }
            if dest.exists() {
                std::fs::remove_dir_all(&dest)
                    .with_context(|| format!("could not replace {}", dest.display()))?;
            }
            let _ = std::fs::remove_file(sign::signature_path(&dest));
            std::fs::rename(&staging, &dest)
                .with_context(|| format!("could not write {}", dest.display()))?;

            // Read once: for the digest that is kept, and for the signature.
            let content = sign::Content::read(&dest, ossl::Hash::Sha256)?;
            let content_sha256 = content.digest()?;

            let saved_at = Utc::now();
            let origin = Origin {
                tool: format!("zernel {}", env!("CARGO_PKG_VERSION")),
                model: label.clone(),
                saved_at: saved_at.to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
                run: run_origin,
            };

            let mut registry = load_registry();
            // Remove old entry with same name:tag
            registry.retain(|e| !(e.name == model_name && e.tag == model_tag));

            let version = format!(
                "{}.0.0",
                registry.iter().filter(|e| e.name == model_name).count() + 1
            );

            registry.push(ModelEntry {
                name: model_name.clone(),
                version: version.clone(),
                tag: model_tag.clone(),
                source_path: path.clone(),
                saved_at: saved_at.to_rfc3339(),
                git_commit,
                size_bytes: size,
                origin: Some(origin.clone()),
                content_sha256: Some(content_sha256),
            });

            save_registry(&registry)?;

            println!("Saved model: {label}");
            println!("  Version: {version}");
            println!("  Size:    {}", format_size(size));
            println!("  Path:    {}", dest.display());
            match &origin.run {
                Some(run) if run.link == "named" => {
                    println!("  Run:     {}, as you named it", run.id)
                }
                Some(run) => println!(
                    "  Run:     {}: this was last written in its folder while it ran",
                    run.id
                ),
                None if runs_fitting > 1 => {
                    println!("  Run:     not named: {runs_fitting} runs were going in that folder when this was");
                    println!("           written. Name the one with --run <id>");
                }
                None => {
                    println!("  Run:     none found that wrote this. Name one with --run <id>");
                }
            }
            match signing {
                Signing::With(key_name, private) => {
                    let (_, files) = model_origin::sign_model(
                        &dest,
                        Some(&origin),
                        &private,
                        true,
                        Some(content),
                    )?;
                    println!(
                        "  Signed:  key '{key_name}' ({}, id {}), {files} file{}",
                        private.level.signature,
                        keys::short(&private.public()?.sign_id()?),
                        if files == 1 { "" } else { "s" }
                    );
                    println!("  Check:   zernel model verify {label}");
                }
                Signing::Without(why) => {
                    println!("  Signed:  no: {why}.");
                    println!("           Sign it later with: zernel model sign {label}");
                }
            }
        }
        ModelCommands::List { json } => {
            let registry = load_registry();
            let known = model_origin::known_keys(&super::pqc::store());
            if json {
                println!(
                    "{}",
                    list_json(
                        &registry,
                        &registry_dir(),
                        &known,
                        model_origin::signing_available()
                    )?
                );
                return Ok(());
            }
            if registry.is_empty() {
                println!("No models saved. Use `zernel model save <path>` to register one.");
                return Ok(());
            }

            let header = format!(
                "{:<20} {:<10} {:<12} {:>10} {:<10} {}",
                "Name", "Version", "Tag", "Size", "Saved", "Signed by"
            );
            println!("{header}");
            println!("{}", "-".repeat(84));

            for entry in &registry {
                let saved = entry.saved_at.get(..10).unwrap_or(&entry.saved_at); // just date
                let folder = registry_dir().join(&entry.name).join(&entry.tag);
                let signed = match model_origin::signature_note(&folder, &known) {
                    Some(note) => note
                        .key_name
                        .unwrap_or_else(|| "a key not in your key store".into()),
                    None => "not signed".into(),
                };
                println!(
                    "{:<20} {:<10} {:<12} {:>10} {:<10} {}",
                    entry.name,
                    entry.version,
                    entry.tag,
                    format_size(entry.size_bytes),
                    saved,
                    signed,
                );
            }
            println!();
            println!("A signature is checked with: zernel model verify <name>:<tag>");
        }
        ModelCommands::Sign {
            model,
            key,
            replace,
        } => {
            let (entry, folder) = saved(&model)?;
            let label = format!("{}:{}", entry.name, entry.tag);
            if !model_origin::signing_available() {
                return Err(ossl::unsupported(keys::LEVELS[0].signature));
            }
            let private = super::pqc::store().load_private(&key)?;
            // The origin describes the files as they were saved. Signing
            // it over other files would put a false statement under a
            // valid signature.
            let content = sign::Content::read(&folder, ossl::Hash::Sha256)?;
            if let Some(saved) = &entry.content_sha256 {
                if &content.digest()? != saved {
                    bail!(
                        "the files of {label} are not the ones that were saved, so its origin no longer describes them. Save the model again from files you trust: zernel model save <path> --name {} --tag {}",
                        entry.name,
                        entry.tag
                    );
                }
            }
            // A model saved before origins were noted still gets a
            // statement of what it is and when it was saved.
            let origin = entry.origin.clone().unwrap_or_else(|| Origin {
                tool: format!("zernel {}", env!("CARGO_PKG_VERSION")),
                model: label.clone(),
                saved_at: entry.saved_at.clone(),
                run: None,
            });
            let (signature, files) =
                model_origin::sign_model(&folder, Some(&origin), &private, replace, Some(content))?;
            println!("Signed {label}");
            println!("  Files:     {files}");
            println!(
                "  Key:       {key} ({}, id {})",
                private.level.signature,
                keys::short(&private.public()?.sign_id()?)
            );
            match &origin.run {
                Some(run) => println!("  Origin:    run {}", run.id),
                None => println!("  Origin:    no run on record"),
            }
            println!("  Signature: {}", signature.display());
            println!("  To check:  zernel model verify {label}");
        }
        ModelCommands::Verify {
            model,
            public,
            json,
        } => {
            let report = check(&model, public.as_deref())?;
            if json {
                println!("{}", serde_json::to_string(&report)?);
            } else {
                print_report(&report);
            }
            if !report.is_valid() {
                // The finding is on the output. The exit code is for
                // scripts: anything but a valid signature fails.
                let _ = std::io::stdout().flush();
                std::process::exit(1);
            }
        }
        ModelCommands::Deploy {
            model,
            target,
            port,
            registry: docker_registry,
            region,
            instance_type,
        } => {
            let (name, tag) = model.split_once(':').unwrap_or((&model, "latest"));

            let registry = load_registry();
            let entry = registry
                .iter()
                .find(|e| e.name == name && e.tag == tag)
                .ok_or_else(|| anyhow::anyhow!("model not found: {name}:{tag}"))?;

            let model_path = registry_dir().join(name).join(tag);

            println!(
                "Deploying {name}:{tag} (v{}) to {target} on port {port}",
                entry.version
            );
            println!("  Source: {}", model_path.display());

            match target.as_str() {
                "local" => {
                    // Check vllm is installed
                    let vllm_check = std::process::Command::new("python3")
                        .args(["-c", "import vllm; print(vllm.__version__)"])
                        .output();

                    match vllm_check {
                        Ok(output) if output.status.success() => {
                            let version =
                                String::from_utf8_lossy(&output.stdout).trim().to_string();
                            println!("  vLLM:   v{version}");
                        }
                        _ => {
                            println!();
                            println!("  vLLM not found. Install with: pip install vllm");
                            println!(
                                "  Or run manually: python3 -m vllm.entrypoints.openai.api_server --model {} --port {port}",
                                model_path.display()
                            );
                            return Ok(());
                        }
                    }

                    println!();
                    println!("Starting vLLM inference server...");
                    println!("  URL: http://localhost:{port}/v1");
                    println!("  Press Ctrl+C to stop");
                    println!();

                    // Launch vLLM
                    let status = tokio::process::Command::new("python3")
                        .args([
                            "-m",
                            "vllm.entrypoints.openai.api_server",
                            "--model",
                            &model_path.to_string_lossy(),
                            "--port",
                            &port.to_string(),
                        ])
                        .status()
                        .await
                        .with_context(|| "failed to start vLLM server")?;

                    if !status.success() {
                        anyhow::bail!("vLLM exited with code {}", status.code().unwrap_or(-1));
                    }
                }
                "docker" => {
                    println!();

                    // Generate Dockerfile
                    let dockerfile_content = format!(
                        "FROM vllm/vllm-openai:latest\n\
                         COPY . /model\n\
                         EXPOSE {port}\n\
                         ENTRYPOINT [\"python3\", \"-m\", \"vllm.entrypoints.openai.api_server\", \
                         \"--model\", \"/model\", \"--port\", \"{port}\"]\n"
                    );

                    let dockerfile_path = model_path.join("Dockerfile.zernel");
                    std::fs::write(&dockerfile_path, &dockerfile_content)?;
                    println!("  Generated: {}", dockerfile_path.display());

                    let image_tag = format!("zernel-{name}:{tag}");
                    println!("  Building Docker image: {image_tag}");

                    let build_status = std::process::Command::new("docker")
                        .args(["build", "-t", &image_tag, "-f"])
                        .arg(&dockerfile_path)
                        .arg(&model_path)
                        .status()?;

                    if !build_status.success() {
                        anyhow::bail!("docker build failed");
                    }

                    println!("  Image built: {image_tag}");

                    if let Some(ref reg) = docker_registry {
                        let remote_tag = format!("{reg}/{image_tag}");
                        println!("  Pushing to {remote_tag}...");

                        std::process::Command::new("docker")
                            .args(["tag", &image_tag, &remote_tag])
                            .status()?;

                        let push_status = std::process::Command::new("docker")
                            .args(["push", &remote_tag])
                            .status()?;

                        if push_status.success() {
                            println!("  Pushed: {remote_tag}");
                        } else {
                            anyhow::bail!("docker push failed");
                        }
                    }

                    println!();
                    println!("Run locally: docker run --gpus all -p {port}:{port} {image_tag}");
                }

                "sagemaker" => {
                    println!();
                    println!("  Region:   {region}");
                    println!("  Instance: {instance_type}");

                    // Check AWS CLI
                    let aws_check = std::process::Command::new("aws")
                        .args(["sts", "get-caller-identity"])
                        .output();

                    match aws_check {
                        Ok(output) if output.status.success() => {
                            let identity = String::from_utf8_lossy(&output.stdout);
                            println!("  AWS:      authenticated");
                            let _ = identity;
                        }
                        _ => {
                            println!();
                            println!("  AWS CLI not configured. Run: aws configure");
                            return Ok(());
                        }
                    }

                    let s3_path = format!("s3://zernel-models/{name}/{tag}/");
                    println!("  Uploading to {s3_path}...");

                    let sync_status = std::process::Command::new("aws")
                        .args([
                            "s3",
                            "sync",
                            &model_path.to_string_lossy(),
                            &s3_path,
                            "--region",
                            &region,
                        ])
                        .status()?;

                    if !sync_status.success() {
                        anyhow::bail!("aws s3 sync failed");
                    }

                    let sm_model_name = format!("zernel-{name}-{tag}");

                    println!("  Creating SageMaker model: {sm_model_name}");
                    let create_status = std::process::Command::new("aws")
                        .args([
                            "sagemaker", "create-model",
                            "--model-name", &sm_model_name,
                            "--primary-container",
                            &format!("Image=763104351884.dkr.ecr.{region}.amazonaws.com/huggingface-pytorch-inference:2.1.0-transformers4.37.0-gpu-py310-cu118-ubuntu20.04,ModelDataUrl={s3_path}"),
                            "--execution-role-arn", "arn:aws:iam::role/SageMakerExecutionRole",
                            "--region", &region,
                        ])
                        .status()?;

                    if !create_status.success() {
                        println!("  SageMaker model creation failed.");
                        println!("  You may need to configure the IAM role and container image.");
                        println!(
                            "  Manual: aws sagemaker create-model --model-name {sm_model_name} ..."
                        );
                        return Ok(());
                    }

                    println!("  Creating endpoint config...");
                    let _ = std::process::Command::new("aws")
                        .args([
                            "sagemaker", "create-endpoint-config",
                            "--endpoint-config-name", &format!("{sm_model_name}-config"),
                            "--production-variants",
                            &format!("VariantName=default,ModelName={sm_model_name},InstanceType={instance_type},InitialInstanceCount=1"),
                            "--region", &region,
                        ])
                        .status();

                    println!("  Creating endpoint...");
                    let _ = std::process::Command::new("aws")
                        .args([
                            "sagemaker",
                            "create-endpoint",
                            "--endpoint-name",
                            &sm_model_name,
                            "--endpoint-config-name",
                            &format!("{sm_model_name}-config"),
                            "--region",
                            &region,
                        ])
                        .status();

                    println!();
                    println!("  Endpoint: {sm_model_name}");
                    println!("  Check status: aws sagemaker describe-endpoint --endpoint-name {sm_model_name} --region {region}");
                }

                other => {
                    println!();
                    println!("Unknown target: '{other}'");
                    println!("Available: local, docker, sagemaker");
                }
            }
        }
    }
    Ok(())
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let ft = entry.file_type()?;
        let dest_path = dst.join(entry.file_name());
        if ft.is_file() {
            std::fs::copy(entry.path(), &dest_path)?;
        } else if ft.is_dir() {
            copy_dir_recursive(&entry.path(), &dest_path)?;
        }
    }
    Ok(())
}

/// What `zernel model list --json` prints. Other programs read it, so the
/// shape is a contract: `schema` goes up when a field is removed or changes
/// meaning.
///
/// `signature` says who a signature names and is not a finding: nothing
/// is checked for a list. `zernel model verify --json` checks. `signing`
/// says whether this system can sign, and with which keys of the user's
/// own.
fn list_json(
    registry: &[ModelEntry],
    dir: &Path,
    known: &[KnownKey],
    can_sign: bool,
) -> Result<String> {
    let models: Vec<serde_json::Value> = registry
        .iter()
        .map(|entry| {
            let folder = dir.join(&entry.name).join(&entry.tag);
            serde_json::json!({
                "signature": model_origin::signature_note(&folder, known),
                "origin": entry.origin,
                "name": entry.name,
                "tag": entry.tag,
                "version": entry.version,
                "size_bytes": entry.size_bytes,
                "saved_at": entry.saved_at,
                "git_commit": entry.git_commit,
                "source_path": entry.source_path,
                "path": dir.join(&entry.name).join(&entry.tag).display().to_string(),
            })
        })
        .collect();
    let own: Vec<&str> = known
        .iter()
        .filter(|key| key.own)
        .map(|key| key.name.as_str())
        .collect();
    Ok(serde_json::to_string(&serde_json::json!({
        "schema": 1,
        "models": models,
        "signing": { "available": can_sign, "keys": own },
    }))?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_list_is_json_other_programs_can_rely_on() {
        let registry = vec![ModelEntry {
            name: "resnet".into(),
            version: "1.0.0".into(),
            tag: "latest".into(),
            source_path: "./ckpt".into(),
            saved_at: "2026-11-10T12:00:00+00:00".into(),
            git_commit: None,
            size_bytes: 2048,
            origin: None,
            content_sha256: None,
        }];
        let text = list_json(&registry, Path::new("/home/u/.zernel/models"), &[], true).unwrap();
        let json: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(json["schema"], 1);
        assert_eq!(json["models"][0]["name"], "resnet");
        assert_eq!(json["models"][0]["size_bytes"], 2048);
        assert!(json["models"][0]["git_commit"].is_null());
        assert!(json["models"][0]["signature"].is_null());
        assert!(json["models"][0]["origin"].is_null());
        assert_eq!(json["signing"]["available"], true);
        assert_eq!(json["signing"]["keys"].as_array().unwrap().len(), 0);
        assert!(json["models"][0]["path"]
            .as_str()
            .unwrap()
            .ends_with("resnet/latest"));
    }

    #[test]
    fn an_empty_registry_is_an_empty_list() {
        let json: serde_json::Value =
            serde_json::from_str(&list_json(&[], Path::new("/x"), &[], false).unwrap()).unwrap();
        assert_eq!(json["models"].as_array().unwrap().len(), 0);
    }

    #[test]
    fn a_registry_from_before_origins_is_still_read() {
        let old = r#"[{"name":"resnet","version":"1.0.0","tag":"latest","source_path":"./ckpt","saved_at":"2026-11-10T12:00:00+00:00","git_commit":null,"size_bytes":2048}]"#;
        let entries: Vec<ModelEntry> = serde_json::from_str(old).unwrap();
        assert!(entries[0].origin.is_none());
        assert!(entries[0].content_sha256.is_none());
        // And written back without the fields it never had.
        let back = serde_json::to_string(&entries).unwrap();
        assert!(!back.contains("origin") && !back.contains("content_sha256"));
    }

    #[test]
    fn the_list_names_the_run_and_the_signer() {
        let registry = vec![ModelEntry {
            name: "starter".into(),
            version: "1.0.0".into(),
            tag: "v1".into(),
            source_path: "models/starter.pt".into(),
            saved_at: "2026-11-12T10:02:00+00:00".into(),
            git_commit: None,
            size_bytes: 7,
            origin: Some(Origin {
                tool: "zernel 0.1.0".into(),
                model: "starter:v1".into(),
                saved_at: "2026-11-12T10:02:00Z".into(),
                run: None,
            }),
            content_sha256: Some("ab".repeat(32)),
        }];
        let tmp = tempfile::tempdir().unwrap();
        let text = list_json(&registry, tmp.path(), &[], false).unwrap();
        let json: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(json["models"][0]["origin"]["model"], "starter:v1");
        assert!(json["models"][0]["origin"].get("run").is_none());
        assert!(json["models"][0]["signature"].is_null());
    }
}
