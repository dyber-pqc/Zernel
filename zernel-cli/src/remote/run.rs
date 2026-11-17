// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! A run on a machine.
//!
//! On the machine the script runs in a session of its own (`setsid`), so
//! that it goes on when the connection is gone and can be stopped as one
//! process group. It writes to files beside the copy of the folder:
//!
//! ```text
//! ~/zernel-runs/<folder>/.zernel-remote/<id>/out      what it printed
//! ~/zernel-runs/<folder>/.zernel-remote/<id>/err      its error output
//! ~/zernel-runs/<folder>/.zernel-remote/<id>/started  made as it started
//! ~/zernel-runs/<folder>/.zernel-remote/<id>/exit     its exit code, once it has ended
//! ```
//!
//! Here, zernel follows those files over the connection and records what
//! comes as it does for a run on this machine: the log, the metrics and
//! their history, and what the run uses of the machine, looked at over the
//! same connection. Beside them:
//!
//! ```text
//! ~/.zernel/experiments/<id>/remote.json
//! {"schema":1,"machine":"gpu","address":"ada@10.0.0.5","folder":"/home/ada/zernel-runs/digits-1a2b3c4d",
//!  "pid":4242,"kex":"mlkem768x25519-sha256","out_bytes":5120,"err_bytes":0,...}
//! ```
//!
//! `out_bytes` and `err_bytes` say how much of each file is here, so that
//! `zernel run --attach` goes on from there. What the script printed while
//! nobody followed is read then, and its metrics are dated when they are
//! read, not when they were printed.

use super::kex;
use super::machines;
use super::ssh::{self, quote, Connection};
use super::sync;
use crate::commands::run::{keep, numbers_only, stop_requests, Log, EXIT_INTERRUPTED};
use crate::experiments::store::{Experiment, ExperimentStatus, ExperimentStore};
use crate::experiments::tracker::{self, MetricExtractor};
use crate::experiments::{context, outputs, params, process, series, usage};
use anyhow::{anyhow, bail, Context as _, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncRead, BufReader};
use tokio::sync::watch;

pub const FILE_NAME: &str = "remote.json";
pub const SCHEMA: u32 = 1;

/// How long a script gets to stop by itself before it is killed.
const STOP_GRACE: Duration = Duration::from_secs(10);
/// How long the last output is waited for once the following has ended.
const DRAIN_GRACE: Duration = Duration::from_secs(5);
/// The record and `remote.json` are brought up to date this often.
const RECORD_EVERY: Duration = Duration::from_secs(1);
/// How long a lost connection is tried again before zernel lets go.
const RECONNECT_FOR: Duration = Duration::from_secs(600);
const RECONNECT_EVERY: Duration = Duration::from_secs(10);
/// How long one look at the machine may take.
const LOOK_TIME: Duration = Duration::from_secs(20);
/// Exit code of a zernel that let go of a run that goes on (EX_TEMPFAIL).
pub const EXIT_LET_GO: i32 = 75;

/// What is kept here of a run on a machine.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Remote {
    pub schema: u32,
    /// The name in ~/.ssh/config.
    pub machine: String,
    /// user@host:port as it was when the run started.
    pub address: String,
    /// The copy of the folder on the machine.
    pub folder: String,
    /// The process (and session) of the run there.
    pub pid: u32,
    pub python: String,
    #[serde(default)]
    pub kex: Option<String>,
    #[serde(default)]
    pub host_key: Option<String>,
    pub started_at: DateTime<Utc>,
    #[serde(default)]
    pub out_bytes: u64,
    #[serde(default)]
    pub err_bytes: u64,
    #[serde(default)]
    pub rsync: bool,
    #[serde(default)]
    pub clk_tck: Option<f64>,
    #[serde(default)]
    pub page_size: Option<f64>,
    #[serde(default)]
    pub gpus: bool,
}

impl Remote {
    fn run_folder(&self, id: &str) -> String {
        format!("{}/.zernel-remote/{id}", self.folder)
    }
}

pub fn read(dir: &Path) -> Option<Remote> {
    let text = std::fs::read_to_string(dir.join(FILE_NAME)).ok()?;
    serde_json::from_str::<Remote>(&text)
        .ok()
        .filter(|remote| remote.schema == SCHEMA)
}

fn write(dir: &Path, remote: &Remote) -> std::io::Result<()> {
    let text = serde_json::to_string(remote).map_err(std::io::Error::other)?;
    let new = dir.join(format!("{FILE_NAME}.new"));
    std::fs::write(&new, text)?;
    std::fs::rename(new, dir.join(FILE_NAME))
}

fn say(line: std::fmt::Arguments) {
    let _ = writeln!(std::io::stdout(), "{line}");
}

fn note(line: std::fmt::Arguments) {
    let _ = writeln!(std::io::stderr(), "zernel: {line}");
}

/// The script as a path inside the folder, which is what is copied.
fn script_in_folder(script: &str, cwd: &Path) -> Result<String> {
    let path = Path::new(script);
    let relative = if path.is_absolute() {
        let cwd = std::fs::canonicalize(cwd).unwrap_or_else(|_| cwd.to_path_buf());
        let full = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        full.strip_prefix(&cwd)
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .map_err(|_| {
                anyhow!("{script} is not in this folder. A run on a machine copies this folder there, so the script must be in it.")
            })?
    } else {
        script.trim_start_matches("./").to_string()
    };
    sync::inside(&relative).map_err(|_| {
        anyhow!("{script} is not in this folder. A run on a machine copies this folder there, so the script must be in it.")
    })?;
    if !cwd.join(&relative).is_file() {
        bail!("{script} was not found in this folder");
    }
    Ok(relative)
}

/// What starts the run on the machine. Every word that came from someone
/// is quoted.
fn start_script(
    folder: &str,
    id: &str,
    python: &str,
    script: &str,
    args: &[String],
    setsid: bool,
) -> String {
    let args: Vec<String> = args.iter().map(|a| quote(a)).collect();
    format!(
        r#"set -e
cd
cd {folder}
run=.zernel-remote/{id}
mkdir -p "$run"
: > "$run/out"
: > "$run/err"
touch "$run/started"
p={python}
case "$p" in "~/"*) p="$HOME/${{p#\~/}}" ;; esac
command -v "$p" >/dev/null 2>&1 || {{ echo "$p was not found" >&2; exit 3; }}
R="$PWD/$run"
export R
PYTHONUNBUFFERED=1 nohup {setsid}sh -c 'trap : TERM INT HUP; p="$1"; shift; "$p" "$@" > "$R/out" 2> "$R/err"; echo $? > "$R/exit.new"; mv "$R/exit.new" "$R/exit"' zernel-run "$p" {script} {args} < /dev/null > /dev/null 2>&1 &
echo "pid $!"
echo "folder $PWD"
"#,
        folder = quote(folder),
        python = quote(python),
        setsid = if setsid { "setsid " } else { "" },
        script = quote(script),
        args = args.join(" "),
    )
}

/// What follows the files of a run on the machine: what is in them from
/// where the last follower stopped, and what comes, until the run ends.
fn follow_script(remote: &Remote, id: &str) -> String {
    format!(
        "cd {folder} || exit 4\n\
tail -c +{out} --pid={pid} -F out 2>/dev/null &\n\
tail -c +{err} --pid={pid} -F err >&2 2>/dev/null &\n\
wait\n",
        folder = quote(&remote.run_folder(id)),
        out = remote.out_bytes + 1,
        err = remote.err_bytes + 1,
        pid = remote.pid,
    )
}

/// What tells where a run stands on the machine, and the files it wrote.
fn status_script(remote: &Remote, id: &str) -> String {
    format!(
        r#"cd {run} 2>/dev/null || {{ echo "state missing"; exit 0; }}
if [ -f exit ]; then echo "state exit $(cat exit)"; elif kill -0 -{pid} 2>/dev/null || kill -0 {pid} 2>/dev/null; then echo "state running"; else echo "state gone"; fi
echo "started $(date -r started +%s.%N 2>/dev/null || stat -c %Y started 2>/dev/null)"
if [ -f exit ]; then echo "ended $(date -r exit +%s.%N 2>/dev/null || stat -c %Y exit 2>/dev/null)"; fi
cd ../..
if [ -f .zernel-remote/{id}/exit ]; then
find . -mindepth 1 -maxdepth 9 \( -name '.*' -o -name __pycache__ -o -name node_modules -o -name site-packages \) -prune -o -type f -newer .zernel-remote/{id}/started ! -newer .zernel-remote/{id}/exit -printf 'file %s %T@ %P\n' 2>/dev/null | head -n 2000
else
find . -mindepth 1 -maxdepth 9 \( -name '.*' -o -name __pycache__ -o -name node_modules -o -name site-packages \) -prune -o -type f -newer .zernel-remote/{id}/started -printf 'file %s %T@ %P\n' 2>/dev/null | head -n 2000
fi
exit 0
"#,
        run = quote(&remote.run_folder(id)),
        pid = remote.pid,
        id = id,
    )
}

/// Where a run stands on the machine.
#[derive(Debug, Clone, PartialEq)]
enum There {
    Exited(i32),
    Running,
    /// Ended without leaving its exit code.
    Gone,
    /// Its folder is not there.
    Missing,
}

#[derive(Debug, Default)]
struct Status {
    there: Option<There>,
    /// When the run started and ended, by the machine's clock, in seconds.
    started: Option<f64>,
    ended: Option<f64>,
    files: Vec<outputs::Output>,
    listed: usize,
}

/// A time as `date +%s.%N` prints it. A `date` without %N leaves it
/// unchanged, and only the whole seconds are taken.
fn seconds(text: &str) -> Option<f64> {
    let digits: String = text
        .trim()
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    digits
        .trim_end_matches('.')
        .parse::<f64>()
        .ok()
        .filter(|v| v.is_finite())
}

fn parse_status(text: &str) -> Status {
    let mut status = Status::default();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("state ") {
            status.there = Some(match rest.trim() {
                "running" => There::Running,
                "gone" => There::Gone,
                "missing" => There::Missing,
                other => match other
                    .strip_prefix("exit ")
                    .and_then(|c| c.trim().parse().ok())
                {
                    Some(code) => There::Exited(code),
                    None => There::Gone,
                },
            });
        } else if let Some(rest) = line.strip_prefix("started ") {
            status.started = seconds(rest);
        } else if let Some(rest) = line.strip_prefix("ended ") {
            status.ended = seconds(rest);
        } else if let Some(rest) = line.strip_prefix("file ") {
            status.listed += 1;
            let mut parts = rest.splitn(3, ' ');
            let (Some(size), Some(when), Some(path)) = (parts.next(), parts.next(), parts.next())
            else {
                continue;
            };
            let (Ok(size), Ok(when)) = (size.parse::<u64>(), when.parse::<f64>()) else {
                continue;
            };
            if sync::inside(path).is_err() {
                continue;
            }
            let written = DateTime::<Utc>::from_timestamp(when as i64, 0).unwrap_or_default();
            let name = path.rsplit('/').next().unwrap_or(path);
            status.files.push(outputs::Output {
                path: path.to_string(),
                size_bytes: size,
                written_at: written.to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
                checkpoint: outputs::looks_like_checkpoint(name),
                here: None,
            });
        }
    }
    status
}

// ----------------------------------------------------------- the looks

/// What one look at the machine found.
#[derive(Debug, Default, PartialEq)]
struct Looked {
    pids: Vec<u32>,
    ticks: u64,
    pages: u64,
    /// Seconds since the machine started, from /proc/uptime.
    uptime: Option<f64>,
    gpus: Vec<usage::GpuSample>,
    apps: Vec<(u32, f64)>,
}

/// The processes of the run's session, the time, and the GPUs. `pid` is
/// the run's; its session is read, so that the look works with or
/// without setsid.
fn usage_script(pid: u32, gpus: bool) -> String {
    let mut script = format!(
        r#"echo "now $(cut -d' ' -f1 /proc/uptime 2>/dev/null)"
s=""
if read -r l 2>/dev/null < /proc/{pid}/stat; then r=${{l##*) }}; set -- $r; s=$4; fi
if [ -n "$s" ]; then
for f in /proc/[0-9]*/stat; do
read -r l 2>/dev/null < "$f" || continue
r=${{l##*) }}; set -- $r
[ "$4" = "$s" ] && echo "proc $l"
done
fi
"#
    );
    if gpus {
        script.push_str(
            "echo \"-- gpus\"\nnvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null\n\
echo \"-- apps\"\nnvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null\n",
        );
    }
    script.push_str("exit 0\n");
    script
}

fn parse_usage(text: &str) -> Looked {
    let mut looked = Looked::default();
    let mut section = "";
    let mut gpu_text = String::new();
    let mut app_text = String::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("now ") {
            looked.uptime = rest.trim().parse().ok();
        } else if let Some(stat) = line.strip_prefix("proc ") {
            let Some(pid) = stat.split_whitespace().next().and_then(|p| p.parse().ok()) else {
                continue;
            };
            if let Some((ticks, pages)) = usage::ticks_and_pages(stat) {
                looked.pids.push(pid);
                looked.ticks += ticks;
                looked.pages += pages;
            }
        } else if line == "-- gpus" {
            section = "gpus";
        } else if line == "-- apps" {
            section = "apps";
        } else if section == "gpus" {
            gpu_text.push_str(line);
            gpu_text.push('\n');
        } else if section == "apps" {
            app_text.push_str(line);
            app_text.push('\n');
        }
    }
    looked.gpus = usage::parse_gpus(&gpu_text);
    looked.apps = usage::parse_apps(&app_text);
    looked
}

/// Looks at the processes of a run on a machine, through its connection.
struct RemoteLooker {
    connection: Arc<Connection>,
    pid: u32,
    gpus: bool,
    clk_tck: f64,
    page_mib: f64,
    /// The machine's clock and the tick count of the look before.
    before: Option<(f64, u64)>,
}

impl usage::Looker for RemoteLooker {
    async fn look(&mut self, t: f64) -> Option<usage::Sample> {
        let answer = self
            .connection
            .run(&usage_script(self.pid, self.gpus), LOOK_TIME)
            .await
            .ok()?;
        if !answer.ok() {
            return None;
        }
        let looked = parse_usage(&answer.stdout);
        let mut sample = usage::Sample {
            t,
            cpu: None,
            rss_mib: None,
            gpus: looked.gpus.clone(),
            gpu_mem_run_mib: None,
        };
        if !looked.pids.is_empty() {
            sample.rss_mib = Some(looked.pages as f64 * self.page_mib);
            if let (Some((then, ticks)), Some(now)) = (self.before, looked.uptime) {
                sample.cpu = usage::cpu_percent(ticks, looked.ticks, now - then, self.clk_tck);
            }
            if let Some(now) = looked.uptime {
                self.before = Some((now, looked.ticks));
            }
            if !sample.gpus.is_empty() {
                sample.gpu_mem_run_mib = Some(
                    looked
                        .apps
                        .iter()
                        .filter(|(pid, _)| looked.pids.contains(pid))
                        .map(|(_, memory)| memory)
                        .sum(),
                );
            }
        }
        (sample.cpu.is_some() || sample.rss_mib.is_some() || !sample.gpus.is_empty())
            .then_some(sample)
    }
}

// ---------------------------------------------------------- following

/// Everything one following of a run needs.
struct Follow {
    id: String,
    run_dir: PathBuf,
    db_path: PathBuf,
    connection: Arc<Connection>,
    remote: Arc<Mutex<Remote>>,
    /// When the run started, as an instant of this process.
    started: Instant,
    latest: Arc<Mutex<HashMap<String, f64>>>,
    log: Log,
}

enum Outcome {
    /// The run ended there, or its files are gone.
    Ended,
    /// The connection was lost.
    Lost,
    /// zernel was asked to stop.
    Stopped(&'static str),
}

/// The file that says how much of each stream is here, kept with every
/// line: a zernel killed between two lines leaves the count of the last
/// line it kept, not of one a second before.
pub const TAKEN_FILE: &str = "remote.taken";

#[derive(Clone, Copy)]
enum Stream {
    Out,
    Err,
}

struct Taken {
    out: AtomicU64,
    err: AtomicU64,
    file: Mutex<Option<std::fs::File>>,
}

impl Taken {
    fn new(dir: &Path, out: u64, err: u64) -> Self {
        let file = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(false)
            .open(dir.join(TAKEN_FILE))
            .ok();
        let taken = Self {
            out: AtomicU64::new(out),
            err: AtomicU64::new(err),
            file: Mutex::new(file),
        };
        taken.keep();
        taken
    }

    fn get(&self) -> (u64, u64) {
        (
            self.out.load(Ordering::SeqCst),
            self.err.load(Ordering::SeqCst),
        )
    }

    fn add(&self, stream: Stream, bytes: u64) {
        match stream {
            Stream::Out => self.out.fetch_add(bytes, Ordering::SeqCst),
            Stream::Err => self.err.fetch_add(bytes, Ordering::SeqCst),
        };
        self.keep();
    }

    fn keep(&self) {
        let Ok(mut file) = self.file.lock() else {
            return;
        };
        // Read under the lock, so that the two readers never write an
        // older count over a newer one.
        let (out, err) = self.get();
        if let Some(file) = file.as_mut() {
            // Always the same length, written over itself.
            overwrite(file, format!("{out:020} {err:020}\n").as_bytes());
        }
    }
}

#[cfg(unix)]
fn overwrite(file: &mut std::fs::File, bytes: &[u8]) {
    use std::os::unix::fs::FileExt;
    let _ = file.write_all_at(bytes, 0);
}

#[cfg(not(unix))]
fn overwrite(file: &mut std::fs::File, bytes: &[u8]) {
    use std::io::{Seek, SeekFrom};
    if file.seek(SeekFrom::Start(0)).is_ok() {
        let _ = file.write_all(bytes);
    }
}

/// The counts of `remote.taken`, where there is one.
fn read_taken(dir: &Path) -> Option<(u64, u64)> {
    let text = std::fs::read_to_string(dir.join(TAKEN_FILE)).ok()?;
    let mut numbers = text.split_whitespace().map(|n| n.parse::<u64>());
    match (numbers.next(), numbers.next()) {
        (Some(Ok(out)), Some(Ok(err))) => Some((out, err)),
        _ => None,
    }
}

/// Reads one stream line by line. A line counts as taken once it has been
/// shown and kept.
async fn read_lines<R, F>(stream: R, taken: Arc<Taken>, which: Stream, mut each: F)
where
    R: AsyncRead + Unpin,
    F: FnMut(String),
{
    let mut reader = BufReader::new(stream);
    loop {
        let mut bytes = Vec::new();
        match reader.read_until(b'\n', &mut bytes).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                let text = String::from_utf8_lossy(&bytes);
                each(text.trim_end_matches(['\n', '\r']).to_string());
                taken.add(which, n as u64);
            }
        }
    }
}

impl Follow {
    fn save(&self) {
        if let Ok(remote) = self.remote.lock() {
            let _ = write(&self.run_dir, &remote);
        }
    }

    fn remote(&self) -> Remote {
        self.remote
            .lock()
            .map(|r| r.clone())
            .unwrap_or_else(|e| e.into_inner().clone())
    }

    /// Follows the run until it ends there, the connection is lost, or
    /// zernel is asked to stop.
    async fn once(&self, stop: &mut watch::Receiver<Option<&'static str>>) -> Outcome {
        let remote = self.remote();
        let Ok(mut child) = self
            .connection
            .start(&follow_script(&remote, &self.id))
            .await
        else {
            return Outcome::Lost;
        };
        let (Some(stdout), Some(stderr)) = (child.stdout.take(), child.stderr.take()) else {
            return Outcome::Lost;
        };

        let taken = Arc::new(Taken::new(
            &self.run_dir,
            remote.out_bytes,
            remote.err_bytes,
        ));

        // What the run uses of the machine, looked at while this lasts.
        let (looked_enough, looking_until) = watch::channel(false);
        let looking = tokio::spawn(usage::record_with(
            RemoteLooker {
                connection: Arc::clone(&self.connection),
                pid: remote.pid,
                gpus: remote.gpus,
                clk_tck: remote.clk_tck.unwrap_or(100.0),
                page_mib: remote.page_size.unwrap_or(4096.0) / (1024.0 * 1024.0),
                before: None,
            },
            self.run_dir.clone(),
            self.started,
            looking_until,
        ));

        let out_reader = tokio::spawn({
            let taken = Arc::clone(&taken);
            let latest = Arc::clone(&self.latest);
            let log = Arc::clone(&self.log);
            let id = self.id.clone();
            let db_path = self.db_path.clone();
            let run_dir = self.run_dir.clone();
            let started = self.started;
            async move {
                let extractor = MetricExtractor::new();
                let store = ExperimentStore::open(&db_path).ok();
                let mut history = series::Writer::append_to(&run_dir).ok();
                let mut recorded = Instant::now();
                read_lines(stdout, taken, Stream::Out, move |line| {
                    say(format_args!("{line}"));
                    keep(&log, &line);
                    let extracted = extractor.extract_from_line(&line);
                    if extracted.is_empty() {
                        return;
                    }
                    if let Some(history) = history.as_mut() {
                        let _ = history.append(started.elapsed().as_secs_f64(), &extracted);
                    }
                    let Ok(mut latest) = latest.lock() else {
                        return;
                    };
                    latest.extend(extracted);
                    if recorded.elapsed() >= RECORD_EVERY {
                        if let Some(store) = &store {
                            let _ = store.update_metrics(&id, &numbers_only(&latest));
                        }
                        recorded = Instant::now();
                    }
                })
                .await;
            }
        });
        let err_reader = tokio::spawn({
            let taken = Arc::clone(&taken);
            let log = Arc::clone(&self.log);
            async move {
                read_lines(stderr, taken, Stream::Err, |line| {
                    let _ = writeln!(std::io::stderr(), "{line}");
                    keep(&log, &line);
                })
                .await;
            }
        });

        // How much of each stream is here, kept as it grows.
        let keeping = tokio::spawn({
            let remote = Arc::clone(&self.remote);
            let run_dir = self.run_dir.clone();
            let taken = Arc::clone(&taken);
            async move {
                loop {
                    tokio::time::sleep(RECORD_EVERY).await;
                    if let Ok(mut remote) = remote.lock() {
                        (remote.out_bytes, remote.err_bytes) = taken.get();
                        let _ = write(&run_dir, &remote);
                    }
                }
            }
        });

        let outcome = tokio::select! {
            status = child.wait() => match status.ok().and_then(|s| s.code()) {
                // ssh's own code: the connection is gone.
                Some(255) | None => Outcome::Lost,
                Some(_) => Outcome::Ended,
            },
            _ = stop.changed() => {
                let why = (*stop.borrow_and_update()).unwrap_or("Asked to stop");
                let _ = child.start_kill();
                let _ = child.wait().await;
                Outcome::Stopped(why)
            }
        };

        let _ = tokio::time::timeout(DRAIN_GRACE, async {
            let _ = out_reader.await;
            let _ = err_reader.await;
        })
        .await;
        keeping.abort();
        let _ = looked_enough.send(true);
        let _ = tokio::time::timeout(DRAIN_GRACE, looking).await;
        if let Ok(mut remote) = self.remote.lock() {
            (remote.out_bytes, remote.err_bytes) = taken.get();
        }
        self.save();
        outcome
    }

    /// Ends the run on the machine: asks it to stop, and kills it when it
    /// does not within STOP_GRACE.
    /// A second request to stop, while this waits, lets go at once.
    async fn stop_there(&self, stop: &mut watch::Receiver<Option<&'static str>>) {
        let remote = self.remote();
        let pid = remote.pid;
        let run = quote(&remote.run_folder(&self.id));
        let _ = self
            .connection
            .run(
                &format!("kill -TERM -{pid} 2>/dev/null || kill -TERM {pid} 2>/dev/null\nexit 0\n"),
                ssh::COMMAND_TIME,
            )
            .await;
        let check = format!(
            "if [ -f {run}/exit ]; then echo ended; elif kill -0 -{pid} 2>/dev/null || kill -0 {pid} 2>/dev/null; then echo running; else echo ended; fi\n"
        );
        let deadline = Instant::now() + STOP_GRACE;
        while Instant::now() < deadline {
            match self.connection.run(&check, ssh::COMMAND_TIME).await {
                Ok(answer) if answer.stdout.trim() == "ended" => return,
                Ok(_) => {}
                Err(_) => return,
            }
            tokio::select! {
                _ = tokio::time::sleep(Duration::from_secs(1)) => {}
                _ = stop.changed() => {
                    let _ = stop.borrow_and_update();
                    note(format_args!("asked again: letting go at once."));
                    let_go(self);
                }
            }
        }
        note(format_args!(
            "the script is still running after {} seconds. Ending it.",
            STOP_GRACE.as_secs()
        ));
        let _ = self
            .connection
            .run(
                &format!("kill -KILL -{pid} 2>/dev/null || kill -KILL {pid} 2>/dev/null\nexit 0\n"),
                ssh::COMMAND_TIME,
            )
            .await;
    }

    /// A new connection after one was lost. Tried for RECONNECT_FOR, with
    /// keys that need no question (an agent, a key without a passphrase).
    async fn reconnect(&mut self) -> bool {
        let remote = self.remote();
        note(format_args!(
            "the connection to {} was lost. The run goes on there. Trying again for {} minutes.",
            remote.machine,
            RECONNECT_FOR.as_secs() / 60
        ));
        let deadline = Instant::now() + RECONNECT_FOR;
        while Instant::now() < deadline {
            tokio::time::sleep(RECONNECT_EVERY).await;
            match Connection::open(&remote.machine, false).await {
                Ok(connection) => {
                    if let (Some(was), Some(now)) = (&remote.host_key, &connection.seen.host_key) {
                        if was != now {
                            note(format_args!(
                                "{} now shows the host key {now}, not {was}. Not following it over this connection.",
                                remote.machine
                            ));
                            return false;
                        }
                    }
                    note(format_args!("connected to {} again.", remote.machine));
                    self.connection = Arc::new(connection);
                    return true;
                }
                Err(ssh::Failure::UnknownHostKey { .. } | ssh::Failure::ChangedHostKey { .. }) => {
                    note(format_args!(
                        "the host key of {} is no longer the one that was trusted. Not connecting.",
                        remote.machine
                    ));
                    return false;
                }
                Err(_) => {}
            }
        }
        false
    }

    /// Asks where the run stands there.
    async fn status(&self) -> Option<Status> {
        let remote = self.remote();
        let answer = self
            .connection
            .run(&status_script(&remote, &self.id), ssh::COMMAND_TIME)
            .await
            .ok()?;
        answer.ok().then(|| parse_status(&answer.stdout))
    }
}

/// Lets go of a run that goes on on its machine: the record stays
/// "Running", and says it is not followed.
fn let_go(follow: &Follow) -> ! {
    follow.save();
    follow.connection.close();
    process::clear(&follow.run_dir);
    let remote = follow.remote();
    note(format_args!(
        "zernel has let go of {}. It goes on on {} unless it was stopped there. Follow it again with: zernel run --attach {}",
        follow.id, remote.machine, follow.id
    ));
    std::process::exit(EXIT_LET_GO);
}

/// Follows a run to its end and finishes its record.
async fn follow_to_the_end(mut follow: Follow) -> Result<()> {
    let mut stop = stop_requests()?;
    let mut stopping: Option<&'static str> = None;
    let status = loop {
        match follow.once(&mut stop).await {
            Outcome::Ended => match follow.status().await {
                Some(status) if status.there == Some(There::Running) => continue,
                Some(status) => break status,
                None => {
                    if !follow.reconnect().await {
                        let_go(&follow);
                    }
                }
            },
            Outcome::Stopped(why) => {
                if stopping.is_some() {
                    // Asked twice: let go at once, whatever happens there.
                    let_go(&follow);
                }
                let machine = follow.remote().machine;
                note(format_args!("{why}. Stopping the script on {machine}."));
                stopping = Some(why);
                follow.stop_there(&mut stop).await;
            }
            Outcome::Lost => {
                if !follow.reconnect().await {
                    let_go(&follow);
                }
            }
        }
    };
    finish(&follow, status, stopping).await
}

async fn finish(follow: &Follow, status: Status, stopping: Option<&'static str>) -> Result<()> {
    let remote = follow.remote();
    let store = ExperimentStore::open(&follow.db_path)?;
    let code = match status.there {
        Some(There::Exited(code)) => Some(code),
        _ => None,
    };
    // 129, 130 and 143: ended by SIGHUP, SIGINT or SIGTERM, as shells
    // report it.
    let stopped = stopping.is_some() || matches!(code, Some(129 | 130 | 143));
    let final_status = match code {
        _ if stopped => ExperimentStatus::Interrupted,
        Some(0) => ExperimentStatus::Done,
        _ => ExperimentStatus::Failed,
    };
    let duration = match (status.started, status.ended) {
        (Some(started), Some(ended)) if ended >= started => ended - started,
        _ => (Utc::now() - remote.started_at).num_milliseconds() as f64 / 1000.0,
    };
    let latest = follow.latest.lock().map(|m| m.clone()).unwrap_or_default();
    store.update_metrics(&follow.id, &numbers_only(&latest))?;
    store.finish(&follow.id, final_status.clone(), duration)?;
    process::clear(&follow.run_dir);

    let truncated = status.listed >= 2000;
    let written = outputs::listed(status.files, truncated, Some(remote.machine.clone()));
    let _ = outputs::write(&follow.run_dir, &written);

    say(format_args!(""));
    say(format_args!("---"));
    say(format_args!("  Status:    {final_status}"));
    match status.there {
        Some(There::Gone) => say(format_args!(
            "  Note:      it ended on {} without leaving its exit code. The machine may have restarted.",
            remote.machine
        )),
        Some(There::Missing) => say(format_args!(
            "  Note:      its folder is gone from {}.",
            remote.machine
        )),
        _ => {}
    }
    say(format_args!("  Duration:  {duration:.1}s"));
    say(format_args!("  Experiment: {}", follow.id));
    say(format_args!(
        "  Machine:   {} ({})",
        remote.machine, remote.address
    ));
    if !latest.is_empty() {
        say(format_args!("  Metrics:"));
        let mut sorted: Vec<_> = latest.iter().collect();
        sorted.sort_by_key(|(k, _)| (*k).clone());
        for (k, v) in sorted {
            say(format_args!(
                "    {k}: {}",
                crate::commands::exp::metric_text(*v, 4)
            ));
        }
    }
    if let Some(used) = usage::read_summary(&follow.run_dir) {
        say(format_args!("  Used:      {}", used.in_words()));
    }
    if !written.files.is_empty() {
        let checkpoints = written.files.iter().filter(|f| f.checkpoint).count();
        let more = if written.truncated { " or more" } else { "" };
        say(format_args!(
            "  Wrote:     {}{more} file{} on {}, {checkpoints} that look{} like a checkpoint. They stay there.",
            written.files.len(),
            if written.files.len() == 1 { "" } else { "s" },
            remote.machine,
            if checkpoints == 1 { "s" } else { "" },
        ));
        say(format_args!(
            "             Fetch one with: zernel exp fetch {} <path>",
            follow.id
        ));
    }
    say(format_args!(""));
    say(format_args!("View: zernel exp show {}", follow.id));
    // Exiting runs no destructors: the connection is closed here.
    follow.connection.close();

    if stopped {
        std::process::exit(EXIT_INTERRUPTED);
    }
    match code {
        Some(0) => Ok(()),
        Some(code) => std::process::exit(code),
        None => std::process::exit(1),
    }
}

/// The time a run started, as an instant of this process.
fn instant_of(started_at: DateTime<Utc>) -> Instant {
    let ago = (Utc::now() - started_at).to_std().unwrap_or_default();
    Instant::now().checked_sub(ago).unwrap_or_else(Instant::now)
}

fn open_log(run_dir: &Path) -> Log {
    Arc::new(Mutex::new(
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(run_dir.join("output.log"))
            .ok(),
    ))
}

fn interactive() -> bool {
    std::io::IsTerminal::is_terminal(&std::io::stdin())
}

/// `zernel run --on <machine> <script> [args]`
pub async fn start(
    machine: &str,
    script: &str,
    args: &[String],
    python: Option<&str>,
) -> Result<()> {
    if !ssh::valid_name(machine) {
        bail!("not a machine name: {machine:?}. See zernel machine list.");
    }
    let python = match python {
        Some(python) if machines::valid_python(python) => python.to_string(),
        Some(python) => bail!("not a Python command or path: {python:?}"),
        None => machines::python_of(machine),
    };
    let cwd = std::env::current_dir().context("this folder cannot be read")?;
    let script = script_in_folder(script, &cwd)?;
    let resolved = ssh::resolve(machine).await?;

    say(format_args!("Zernel Run"));
    say(format_args!("  Script:     {script}"));
    say(format_args!(
        "  Machine:    {machine} ({})",
        resolved.address()
    ));

    let connection = Connection::open(machine, interactive())
        .await
        .map_err(|failure| anyhow!(failure.explain(machine, Some(&resolved))))?;
    let connection = Arc::new(connection);
    match &connection.seen.kex {
        Some(name) => say(format_args!("  Exchange:   {}", kex::describe(name))),
        None => say(format_args!("  Exchange:   not read")),
    }

    let probe = machines::probe(&connection, &python).await?;
    machines::remember(machine, &probe.checked);
    if probe.checked.python_missing {
        bail!(
            "{python} was not found on {machine}. Set the Python runs there start with: \
             zernel machine set {machine} --python <command or path>"
        );
    }

    let folder = sync::remote_folder(&cwd);
    say(format_args!(
        "  Copying:    this folder to ~/{folder} there"
    ));
    let sent = sync::send(&connection, &cwd, &folder, probe.checked.rsync).await?;
    match (sent.files, sent.bytes) {
        (Some(files), Some(bytes)) => say(format_args!(
            "              {files} file{} changed, {} sent ({})",
            if files == 1 { "" } else { "s" },
            crate::mcp::tools::size_text(bytes),
            sent.how
        )),
        _ => say(format_args!("              copied whole ({})", sent.how)),
    }

    // The record, before the script starts, as for a run here.
    let db_path = tracker::experiments_db_path();
    let store = ExperimentStore::open(&db_path)?;
    let id = tracker::generate_experiment_id();
    let run_dir = tracker::experiment_dir(&id);
    std::fs::create_dir_all(&run_dir)
        .with_context(|| format!("cannot create {}", run_dir.display()))?;
    process::mark(&run_dir).with_context(|| format!("cannot write to {}", run_dir.display()))?;
    let _ = context::write(&run_dir, &context::capture(&script, &cwd));
    let git_commit = std::process::Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string());
    let name = Path::new(&script)
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "unnamed".into());
    let started_at = Utc::now();
    store.insert(&Experiment {
        id: id.clone(),
        name,
        status: ExperimentStatus::Running,
        hyperparams: params::from_args(args),
        metrics: HashMap::new(),
        created_at: started_at,
        finished_at: None,
        git_commit,
        script: Some(script.clone()),
        duration_secs: None,
    })?;
    say(format_args!("  Experiment: {id}"));
    say(format_args!("  Tracking:   enabled"));
    say(format_args!(""));

    let answer = connection
        .run(
            &start_script(&folder, &id, &python, &script, args, probe.setsid),
            ssh::COMMAND_TIME,
        )
        .await;
    let started = answer.as_ref().ok().filter(|a| a.ok()).and_then(|answer| {
        let pid = answer
            .stdout
            .lines()
            .find_map(|l| l.strip_prefix("pid "))
            .and_then(|p| p.trim().parse::<u32>().ok())?;
        let there = answer
            .stdout
            .lines()
            .find_map(|l| l.strip_prefix("folder "))?
            .trim()
            .to_string();
        Some((pid, there))
    });
    let Some((pid, there)) = started else {
        store.finish(&id, ExperimentStatus::Failed, 0.0)?;
        process::clear(&run_dir);
        let why = match &answer {
            Ok(answer) => answer.stderr.trim().to_string(),
            Err(e) => e.to_string(),
        };
        bail!("the script could not be started on {machine}: {why}");
    };

    let remote = Remote {
        schema: SCHEMA,
        machine: machine.to_string(),
        address: resolved.address(),
        folder: there,
        pid,
        python,
        kex: connection.seen.kex.clone(),
        host_key: connection.seen.host_key.clone(),
        started_at,
        out_bytes: 0,
        err_bytes: 0,
        rsync: probe.checked.rsync,
        clk_tck: probe.clk_tck,
        page_size: probe.page_size,
        gpus: !probe.checked.gpus.is_empty(),
    };
    write(&run_dir, &remote)?;

    follow_to_the_end(Follow {
        log: open_log(&run_dir),
        id,
        run_dir,
        db_path,
        connection,
        started: instant_of(started_at),
        remote: Arc::new(Mutex::new(remote)),
        latest: Arc::default(),
    })
    .await
}

/// The record and the remote part of a run, checked.
fn find(id: &str) -> Result<(ExperimentStore, Experiment, PathBuf, Remote)> {
    if !tracker::is_experiment_id(id) {
        bail!("experiment not found: {id}");
    }
    let store = ExperimentStore::open(&tracker::experiments_db_path())?;
    let exp = store
        .get(id)?
        .ok_or_else(|| anyhow!("experiment not found: {id}"))?;
    let run_dir = tracker::experiment_dir(id);
    let mut remote = read(&run_dir).ok_or_else(|| anyhow!("{id} did not run on a machine"))?;
    if let Some((out, err)) = read_taken(&run_dir) {
        remote.out_bytes = out;
        remote.err_bytes = err;
    }
    Ok((store, exp, run_dir, remote))
}

/// Opens a connection for a run, with the host key it started with.
async fn reopen(remote: &Remote) -> Result<Connection> {
    let resolved = ssh::resolve(&remote.machine).await.ok();
    let connection = Connection::open(&remote.machine, interactive())
        .await
        .map_err(|failure| anyhow!(failure.explain(&remote.machine, resolved.as_ref())))?;
    if let (Some(was), Some(now)) = (&remote.host_key, &connection.seen.host_key) {
        if was != now {
            bail!(
                "{} now shows the host key {now}, not {was} as when the run started. Not connecting for this run.",
                remote.machine
            );
        }
    }
    Ok(connection)
}

/// `zernel run --attach <id>`
pub async fn attach(id: &str) -> Result<()> {
    let (_store, exp, run_dir, remote) = find(id)?;
    if process::alive(&run_dir) {
        bail!("{id} is being followed already, by another zernel");
    }
    if exp.status != ExperimentStatus::Running {
        bail!("{id} has ended already: {}", exp.status);
    }
    let connection = reopen(&remote).await?;
    process::mark(&run_dir).with_context(|| format!("cannot write to {}", run_dir.display()))?;
    say(format_args!(
        "Following {id} on {} again. What it printed while nobody followed comes first.",
        remote.machine
    ));
    follow_to_the_end(Follow {
        log: open_log(&run_dir),
        id: id.to_string(),
        db_path: tracker::experiments_db_path(),
        started: instant_of(remote.started_at),
        connection: Arc::new(connection),
        remote: Arc::new(Mutex::new(remote)),
        latest: Arc::new(Mutex::new(exp.metrics.clone())),
        run_dir,
    })
    .await
}

/// `zernel exp fetch <id> <path>`: brings a file a run wrote on its machine
/// to the same place in the folder the run was started from here.
pub async fn fetch(id: &str, path: &str, to: Option<&Path>) -> Result<PathBuf> {
    let (_store, _exp, run_dir, remote) = find(id)?;
    sync::inside(path)?;
    let here = match to {
        Some(to) => to.to_path_buf(),
        None => context::read(&run_dir)
            .and_then(|c| c.folder())
            .filter(|folder| folder.is_dir())
            .ok_or_else(|| {
                anyhow!(
                    "the folder the run was started from is not here any more. Name one with --to."
                )
            })?,
    };
    let connection = reopen(&remote).await?;
    sync::fetch(&connection, &remote.folder, path, &here, remote.rsync).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_start_script_quotes_everything_that_came_from_someone() {
        let args = vec!["--name".to_string(), "it's $(reboot)".to_string()];
        let script = start_script(
            "zernel-runs/digits-1a2b3c4d",
            "exp-1",
            "python3",
            "train.py",
            &args,
            true,
        );
        assert!(script.contains("cd zernel-runs/digits-1a2b3c4d\n"));
        assert!(
            script.contains("zernel-run \"$p\" train.py --name 'it'\\''s $(reboot)' < /dev/null")
        );
        assert!(script.contains("nohup setsid sh -c"));
        let without = start_script("f", "exp-1", "/opt/my env/python", "a b.py", &[], false);
        assert!(without.contains("p='/opt/my env/python'"));
        assert!(without.contains("nohup sh -c"));
        assert!(without.contains("\"$p\" 'a b.py'  < /dev/null"));
    }

    #[test]
    fn a_run_is_followed_from_where_the_last_follower_stopped() {
        let remote = Remote {
            schema: SCHEMA,
            machine: "gpu".into(),
            address: "ada@gpu".into(),
            folder: "/home/ada/zernel-runs/x-1".into(),
            pid: 4242,
            python: "python3".into(),
            kex: None,
            host_key: None,
            started_at: Utc::now(),
            out_bytes: 100,
            err_bytes: 0,
            rsync: true,
            clk_tck: Some(100.0),
            page_size: Some(4096.0),
            gpus: false,
        };
        let script = follow_script(&remote, "exp-1");
        assert!(script.starts_with("cd /home/ada/zernel-runs/x-1/.zernel-remote/exp-1 || exit 4\n"));
        assert!(script.contains("tail -c +101 --pid=4242 -F out"));
        assert!(script.contains("tail -c +1 --pid=4242 -F err"));
        let status = status_script(&remote, "exp-1");
        assert!(status.contains("kill -0 -4242 2>/dev/null || kill -0 4242"));
        // dash takes no "--" before a group.
        assert!(!status.contains("kill -0 --"));
        let start = start_script("f", "exp-1", "python3", "t.py", &[], true);
        assert!(start.contains("sh -c 'trap : TERM INT HUP; "));
    }

    #[test]
    fn where_a_run_stands_is_read() {
        let text = "state exit 0\nstarted 1700000000\nended 1700000123\n\
file 5632 1700000100.5 models/model.pt\nfile 10 1700000101.0 notes/a b.txt\nfile x y z\nfile 1 1.0 ../escape\n";
        let status = parse_status(text);
        assert_eq!(status.there, Some(There::Exited(0)));
        assert_eq!(status.started, Some(1_700_000_000.0));
        assert_eq!(status.ended, Some(1_700_000_123.0));
        let precise = parse_status("started 1700000000.250000000\nended 1700000000.750000000\n");
        assert_eq!(precise.ended.unwrap() - precise.started.unwrap(), 0.5);
        assert_eq!(seconds("1700000000.%N"), Some(1_700_000_000.0));
        assert_eq!(seconds(""), None);
        assert_eq!(status.listed, 4);
        assert_eq!(status.files.len(), 2);
        assert!(status.files[0].checkpoint);
        assert_eq!(status.files[1].path, "notes/a b.txt");
        assert_eq!(parse_status("state running\n").there, Some(There::Running));
        assert_eq!(parse_status("state gone\n").there, Some(There::Gone));
        assert_eq!(parse_status("state missing\n").there, Some(There::Missing));
        assert_eq!(
            parse_status("state exit 143\n").there,
            Some(There::Exited(143))
        );
    }

    #[test]
    fn a_look_at_the_machine_is_read() {
        let text = "now 12345.67\n\
proc 4242 (sh) S 1 4242 4242 0 -1 4194560 100 0 0 0 1 2 0 0 20 0 1 0 100 2000000 200 18446744073709551615\n\
proc 4243 (python3 (x)) R 4242 4242 4242 0 -1 4194304 5000 0 0 0 300 100 0 0 20 0 8 0 101 900000000 50000 18446744073709551615\n\
-- gpus\n0, 93, 10240, 24564\n-- apps\n4243, 9800\n999, 100\n";
        let looked = parse_usage(text);
        assert_eq!(looked.pids, [4242, 4243]);
        assert_eq!(looked.ticks, 3 + 400);
        assert_eq!(looked.pages, 200 + 50000);
        assert_eq!(looked.uptime, Some(12345.67));
        assert_eq!(looked.gpus.len(), 1);
        assert_eq!(looked.apps, [(4243, 9800.0), (999, 100.0)]);
        let bare = parse_usage("now 1.0\n");
        assert!(bare.pids.is_empty() && bare.gpus.is_empty());
    }

    #[test]
    fn what_was_taken_is_kept_with_every_line() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(read_taken(dir.path()), None);
        let taken = Taken::new(dir.path(), 100, 5);
        assert_eq!(read_taken(dir.path()), Some((100, 5)));
        taken.add(Stream::Out, 1_000_000);
        taken.add(Stream::Err, 7);
        assert_eq!(read_taken(dir.path()), Some((1_000_100, 12)));
        // A smaller number written over a longer one leaves nothing behind.
        let again = Taken::new(dir.path(), 1, 2);
        drop(again);
        assert_eq!(read_taken(dir.path()), Some((1, 2)));
    }

    #[test]
    fn the_remote_part_of_a_record_is_kept_and_read_back() {
        let dir = tempfile::tempdir().unwrap();
        let remote = Remote {
            schema: SCHEMA,
            machine: "gpu".into(),
            address: "ada@gpu".into(),
            folder: "/home/ada/zernel-runs/x-1".into(),
            pid: 7,
            python: "python3".into(),
            kex: Some("mlkem768x25519-sha256".into()),
            host_key: Some("ssh-ed25519 SHA256:abc".into()),
            started_at: Utc::now(),
            out_bytes: 12,
            err_bytes: 3,
            rsync: false,
            clk_tck: None,
            page_size: None,
            gpus: true,
        };
        write(dir.path(), &remote).unwrap();
        assert_eq!(read(dir.path()), Some(remote));
        assert!(!dir.path().join(format!("{FILE_NAME}.new")).exists());
    }

    #[test]
    fn only_scripts_in_the_folder_can_run_on_a_machine() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("train.py"), "print(1)").unwrap();
        std::fs::create_dir(dir.path().join("src")).unwrap();
        std::fs::write(dir.path().join("src/run.py"), "print(1)").unwrap();
        assert_eq!(
            script_in_folder("train.py", dir.path()).unwrap(),
            "train.py"
        );
        assert_eq!(
            script_in_folder("./src/run.py", dir.path()).unwrap(),
            "src/run.py"
        );
        let full = dir.path().join("src/run.py");
        assert_eq!(
            script_in_folder(&full.to_string_lossy(), dir.path()).unwrap(),
            "src/run.py"
        );
        assert!(script_in_folder("../train.py", dir.path()).is_err());
        assert!(script_in_folder("/etc/hostname", dir.path()).is_err());
        assert!(script_in_folder("missing.py", dir.path()).is_err());
    }
}
