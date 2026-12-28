// Copyright (C) 2026 Dyber, Inc. — Proprietary

use crate::commands::sched;
use crate::experiments::store::{Experiment, ExperimentStatus, ExperimentStore};
use crate::experiments::tracker::{self, MetricExtractor};
use crate::experiments::{context, outputs, params, process, series, usage};
use anyhow::{Context, Result};
use chrono::Utc;
use std::collections::HashMap;
use std::io::Write;
use std::process::Stdio;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncRead, BufReader};
use tokio::sync::watch;

/// How long a script gets to stop by itself once zernel is told to stop,
/// before it is killed.
const STOP_GRACE: Duration = Duration::from_secs(10);
/// How long to wait for the last output once the script has exited. A
/// worker it left behind can hold the pipe open for ever.
const DRAIN_GRACE: Duration = Duration::from_secs(5);
/// The record is brought up to date this often while the script prints.
const RECORD_EVERY: Duration = Duration::from_secs(1);
/// Exit code of a run stopped by Ctrl+C, as shells report it.
pub(crate) const EXIT_INTERRUPTED: i32 = 130;

/// Run a training script with automatic telemetry and experiment tracking.
pub async fn run(script: &str, args: &[String]) -> Result<()> {
    let db_path = tracker::experiments_db_path();
    let store = ExperimentStore::open(&db_path)?;

    let exp_id = tracker::generate_experiment_id();
    let exp_name = std::path::Path::new(script)
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "unnamed".into());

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

    // The folder and the marker of this process come before the record, so
    // that nothing reading the record finds a run it cannot tell is alive.
    let run_dir = tracker::experiment_dir(&exp_id);
    std::fs::create_dir_all(&run_dir)
        .with_context(|| format!("cannot create {}", run_dir.display()))?;
    process::mark(&run_dir).with_context(|| format!("cannot write to {}", run_dir.display()))?;
    // The run goes in a systemd scope of its own when this user's service
    // manager is there: Zernel's scheduling policy gives the processes of
    // such scopes the CPU first (commands/sched.rs). Elsewhere it runs as
    // any process does.
    let possible = sched::run_scope().await;
    let scope = (possible == sched::Scope::Possible).then(|| sched::scope_unit(&exp_id));
    let policy_on = sched::Kernel::read().is_zernel_policy();
    let cpu_scheduler = if scope.is_some() && policy_on {
        "zernel"
    } else {
        "kernel"
    };

    // Which folder this is and what the script is, byte for byte, for
    // whoever later asks which run wrote a checkpoint. A run goes ahead
    // without it.
    if let Ok(cwd) = std::env::current_dir() {
        let mut context = context::capture(script, &cwd);
        context.cpu_scheduler = Some(cpu_scheduler.into());
        context.scope = scope.clone();
        let _ = context::write(&run_dir, &context);
    }

    let experiment = Experiment {
        id: exp_id.clone(),
        name: exp_name.clone(),
        status: ExperimentStatus::Running,
        hyperparams: params::from_args(args),
        metrics: HashMap::new(),
        created_at: Utc::now(),
        finished_at: None,
        git_commit,
        script: Some(script.to_string()),
        duration_secs: None,
    };

    store.insert(&experiment)?;

    say(format_args!("Zernel Run"));
    say(format_args!("  Experiment: {exp_id}"));
    say(format_args!("  Script:     {script}"));
    say(format_args!("  Tracking:   enabled"));
    if cpu_scheduler == "zernel" {
        say(format_args!(
            "  CPU:        first, by Zernel's scheduling policy"
        ));
    } else if policy_on && possible == sched::Scope::WouldEndAtLogout {
        say(format_args!(
            "  CPU:        not first: without lingering (loginctl enable-linger) a run of an SSH login is not given a scope of its own"
        ));
    }
    say(format_args!(""));

    // Asked for before the script starts, so that a Ctrl+C at any moment
    // ends in a finished record and not in a zernel that is simply gone.
    let mut stop = stop_requests()?;

    let python = detect_python();
    let start = Instant::now();
    let started_at = std::time::SystemTime::now();

    // In a scope, systemd-run makes the scope, puts itself in it and then
    // becomes Python: the process started here is still the script's.
    let mut command = match &scope {
        Some(unit) => {
            let mut c = tokio::process::Command::new("systemd-run");
            c.args(["--user", "--scope", "--quiet", "--collect"])
                .arg(format!("--unit={unit}"))
                .arg(format!("--description=Zernel run {exp_id}"))
                .arg("--")
                .arg(&python);
            c
        }
        None => tokio::process::Command::new(&python),
    };
    let spawned = command
        .arg(script)
        .args(args)
        // Python holds back what it prints to a pipe until several
        // kilobytes have gathered. Metrics are read from that output, so
        // ask for it line by line.
        .env("PYTHONUNBUFFERED", "1")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    let mut child = match spawned {
        Ok(child) => child,
        Err(e) => {
            store.finish(&exp_id, ExperimentStatus::Failed, 0.0)?;
            process::clear(&run_dir);
            return Err(e).with_context(|| format!("failed to launch: {python} {script}"));
        }
    };

    // What the script, and everything it starts, uses of the machine is
    // looked at every few seconds until it ends.
    let (looked_enough, looking_until) = watch::channel(false);
    let looking = child
        .id()
        .map(|pid| tokio::spawn(usage::record(pid, run_dir.clone(), start, looking_until)));

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| anyhow::anyhow!("failed to capture child stdout"))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| anyhow::anyhow!("failed to capture child stderr"))?;

    // The latest value of each metric, shared so that it survives an output
    // reader that never finishes.
    let latest: Arc<Mutex<HashMap<String, f64>>> = Arc::default();
    // One log for both streams: what a script says when it fails is on its
    // error output, and a log without it cannot say why a run failed.
    let log: Log = Arc::new(Mutex::new(
        std::fs::File::create(run_dir.join("output.log")).ok(),
    ));

    let stdout_handle = tokio::spawn({
        let latest = Arc::clone(&latest);
        let log = Arc::clone(&log);
        let exp_id = exp_id.clone();
        let run_dir = run_dir.clone();
        let db_path = db_path.clone();
        async move {
            let extractor = MetricExtractor::new();
            let store = ExperimentStore::open(&db_path).ok();
            let mut history = series::Writer::create(&run_dir).ok();
            let mut recorded = Instant::now();
            let mut reader = BufReader::new(stdout);

            while let Some(line) = next_line(&mut reader).await {
                say(format_args!("{line}"));
                keep(&log, &line);

                let extracted = extractor.extract_from_line(&line);
                if extracted.is_empty() {
                    continue;
                }
                if let Some(ref mut h) = history {
                    let _ = h.append(start.elapsed().as_secs_f64(), &extracted);
                }
                let Ok(mut latest) = latest.lock() else {
                    continue;
                };
                latest.extend(extracted);
                if recorded.elapsed() >= RECORD_EVERY {
                    if let Some(ref s) = store {
                        let _ = s.update_metrics(&exp_id, &numbers_only(&latest));
                    }
                    recorded = Instant::now();
                }
            }
        }
    });

    let stderr_handle = tokio::spawn({
        let log = Arc::clone(&log);
        async move {
            let mut reader = BufReader::new(stderr);
            while let Some(line) = next_line(&mut reader).await {
                let _ = writeln!(std::io::stderr(), "{line}");
                keep(&log, &line);
            }
        }
    });

    let mut stopped = false;
    let status = tokio::select! {
        status = child.wait() => status?,
        _ = stop.changed() => {
            stopped = true;
            let why = (*stop.borrow()).unwrap_or("asked to stop");
            let _ = writeln!(std::io::stderr(), "\nzernel: {why}. Waiting for the script to stop.");
            match tokio::time::timeout(STOP_GRACE, child.wait()).await {
                Ok(status) => status?,
                Err(_) => {
                    let _ = writeln!(
                        std::io::stderr(),
                        "zernel: the script is still running after {} seconds. Ending it.",
                        STOP_GRACE.as_secs()
                    );
                    child.start_kill().ok();
                    child.wait().await?
                }
            }
        }
    };
    let duration = start.elapsed();
    let ended_at = std::time::SystemTime::now();
    let _ = looked_enough.send(true);

    let _ = tokio::time::timeout(DRAIN_GRACE, async {
        let _ = stdout_handle.await;
        let _ = stderr_handle.await;
    })
    .await;
    let latest_metrics = latest.lock().map(|m| m.clone()).unwrap_or_default();

    // A Ctrl+C in a terminal reaches the script as well, and the script can
    // be gone before zernel has looked at its own signal.
    let stopped = stopped || stop.borrow().is_some() || ended_by_stop_signal(&status);
    let final_status = if stopped {
        ExperimentStatus::Interrupted
    } else if status.success() {
        ExperimentStatus::Done
    } else {
        ExperimentStatus::Failed
    };

    // The record first: what follows only prints, and printing can fail
    // when the terminal is gone.
    store.update_metrics(&exp_id, &numbers_only(&latest_metrics))?;
    store.finish(&exp_id, final_status.clone(), duration.as_secs_f64())?;
    process::clear(&run_dir);

    // What it used of the machine, and what it left in this folder. Both
    // come after the record: a run is not lost over either.
    let used = match looking {
        Some(looking) => tokio::time::timeout(DRAIN_GRACE, looking)
            .await
            .ok()
            .and_then(|joined| joined.ok())
            .flatten(),
        None => None,
    };
    let written = std::env::current_dir()
        .ok()
        .map(|cwd| outputs::collect(&cwd, started_at, ended_at));
    if let Some(written) = &written {
        let _ = outputs::write(&run_dir, written);
    }

    say(format_args!(""));
    say(format_args!("---"));
    say(format_args!("  Status:    {final_status}"));
    say(format_args!("  Duration:  {:.1}s", duration.as_secs_f64()));
    say(format_args!("  Experiment: {exp_id}"));

    if !latest_metrics.is_empty() {
        say(format_args!("  Metrics:"));
        let mut sorted: Vec<_> = latest_metrics.iter().collect();
        sorted.sort_by_key(|(k, _)| (*k).clone());
        for (k, v) in sorted {
            say(format_args!("    {k}: {}", super::exp::metric_text(*v, 4)));
        }
    }

    if let Some(used) = &used {
        say(format_args!("  Machine:   {}", used.in_words()));
    }
    if let Some(written) = written.as_ref().filter(|w| !w.files.is_empty()) {
        let checkpoints = written.files.iter().filter(|f| f.checkpoint).count();
        let more = if written.truncated { " or more" } else { "" };
        say(format_args!(
            "  Wrote:     {}{more} file{} in this folder, {checkpoints} that look{} like a checkpoint",
            written.files.len(),
            if written.files.len() == 1 { "" } else { "s" },
            if checkpoints == 1 { "s" } else { "" },
        ));
    }

    say(format_args!(""));
    say(format_args!("View: zernel exp show {exp_id}"));

    if stopped {
        std::process::exit(EXIT_INTERRUPTED);
    }
    if !status.success() {
        std::process::exit(status.code().unwrap_or(1));
    }

    Ok(())
}

/// The log of a run, written by the readers of both of its streams.
pub(crate) type Log = Arc<Mutex<Option<std::fs::File>>>;

/// Adds a line to the log. A log that cannot be written is gone without.
pub(crate) fn keep(log: &Log, line: &str) {
    if let Ok(mut file) = log.lock() {
        if let Some(file) = file.as_mut() {
            let _ = writeln!(file, "{line}");
        }
    }
}

/// The latest values as the record keeps them. A metric whose last reading
/// was NaN or infinite has no value there: its last number would say the
/// run ended well when it did not, and the history (`series`) says when it
/// stopped being one. JSON cannot hold those values either, and one in the
/// record would make all of its metrics unreadable.
pub(crate) fn numbers_only(latest: &HashMap<String, f64>) -> HashMap<String, f64> {
    latest
        .iter()
        .filter(|(_, value)| value.is_finite())
        .map(|(name, value)| (name.clone(), *value))
        .collect()
}

/// Prints a line. A terminal that has gone away must not end the run
/// before its record is finished, so a failed write is let go.
fn say(line: std::fmt::Arguments) {
    let _ = writeln!(std::io::stdout(), "{line}");
}

/// The next line of a stream, without its line ending. Bytes that are not
/// UTF-8 are replaced, never a reason to stop reading: an unread pipe fills
/// up and the script blocks on it.
async fn next_line<R: AsyncRead + Unpin>(reader: &mut BufReader<R>) -> Option<String> {
    let mut bytes = Vec::new();
    match reader.read_until(b'\n', &mut bytes).await {
        Ok(0) | Err(_) => None,
        Ok(_) => {
            let text = String::from_utf8_lossy(&bytes);
            Some(text.trim_end_matches(['\n', '\r']).to_string())
        }
    }
}

/// Reports when zernel is asked to stop: Ctrl+C, a closed terminal, or a
/// signal from another program. Listening for these also keeps them from
/// ending zernel before it has finished the record of the run.
pub(crate) fn stop_requests() -> Result<watch::Receiver<Option<&'static str>>> {
    let (tx, rx) = watch::channel(None);

    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut interrupt = signal(SignalKind::interrupt())?;
        let mut terminate = signal(SignalKind::terminate())?;
        let mut hangup = signal(SignalKind::hangup())?;
        tokio::spawn(async move {
            loop {
                let why = tokio::select! {
                    _ = interrupt.recv() => "Interrupted (Ctrl+C)",
                    _ = terminate.recv() => "Asked to stop (SIGTERM)",
                    _ = hangup.recv() => "The terminal was closed (SIGHUP)",
                };
                if tx.send(Some(why)).is_err() {
                    break;
                }
            }
        });
    }

    #[cfg(not(unix))]
    tokio::spawn(async move {
        while tokio::signal::ctrl_c().await.is_ok() {
            if tx.send(Some("Interrupted (Ctrl+C)")).is_err() {
                break;
            }
        }
    });

    Ok(rx)
}

/// True when the script itself was ended by one of the signals that mean
/// "stop".
#[cfg(unix)]
fn ended_by_stop_signal(status: &std::process::ExitStatus) -> bool {
    use std::os::unix::process::ExitStatusExt;
    matches!(
        status.signal(),
        Some(libc::SIGINT | libc::SIGTERM | libc::SIGHUP)
    )
}

#[cfg(not(unix))]
fn ended_by_stop_signal(_status: &std::process::ExitStatus) -> bool {
    false
}

/// The interpreter a run is started with: see `crate::python`.
fn detect_python() -> String {
    crate::python::display()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn lines_are_read_whatever_their_ending_or_encoding() {
        let data: &[u8] = b"loss: 0.5\r\n\xff\xfe broken\nlast";
        let mut reader = BufReader::new(data);
        assert_eq!(next_line(&mut reader).await.unwrap(), "loss: 0.5");
        assert!(next_line(&mut reader).await.unwrap().ends_with(" broken"));
        assert_eq!(next_line(&mut reader).await.unwrap(), "last");
        assert!(next_line(&mut reader).await.is_none());
    }

    #[test]
    fn a_metric_that_ended_as_not_a_number_has_no_value_in_the_record() {
        let latest = HashMap::from([
            ("loss".to_string(), f64::NAN),
            ("grad_norm".to_string(), f64::INFINITY),
            ("step".to_string(), 120.0),
        ]);
        let kept = numbers_only(&latest);
        assert_eq!(kept, HashMap::from([("step".to_string(), 120.0)]));
        // What the store writes stays readable.
        let text = serde_json::to_string(&kept).unwrap();
        let back: HashMap<String, f64> = serde_json::from_str(&text).unwrap();
        assert_eq!(back, kept);
    }
}
