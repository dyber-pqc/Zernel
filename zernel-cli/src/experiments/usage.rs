// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! What a run used of the machine.
//!
//! While a script runs, `zernel run` looks every few seconds at its
//! processes, the script and everything it started, and writes down what
//! they are using:
//!
//! ```text
//! ~/.zernel/experiments/<id>/usage.jsonl
//! {"t":4.0,"cpu":187.5,"rss_mib":812.3,"gpus":[{"index":0,"util":93.0,"mem_mib":10240.0,"mem_total_mib":24564.0}],"gpu_mem_run_mib":9800.0}
//! ```
//!
//! - `t`: seconds since the run started.
//! - `cpu`: processor time the processes of the run used since the look
//!   before, in percent of one core. 400 is four cores kept busy.
//! - `rss_mib`: memory those processes hold in RAM.
//! - `gpus`: each NVIDIA GPU of the machine as `nvidia-smi` reports it:
//!   how busy it is and how much of its memory is in use, by whoever is
//!   using it. A GPU shared with another job shows that job's use too.
//! - `gpu_mem_run_mib`: GPU memory held by the processes of this run.
//!
//! These are looks, not a meter: what happens between two of them is not
//! seen, and a run that is over within a second has none. The processor
//! and memory figures come from /proc and are there on Linux only. The
//! GPU figures are there only where `nvidia-smi` is. Nothing is made up
//! in place of a figure that could not be read.
//!
//! When the run ends, `usage.json` keeps the summary: the means and the
//! peaks.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tokio::sync::watch;

pub const SAMPLES_FILE: &str = "usage.jsonl";
pub const SUMMARY_FILE: &str = "usage.json";

/// The first look comes early, so that a short run has one at all.
const FIRST_AFTER: Duration = Duration::from_secs(1);
/// How long `nvidia-smi` gets to answer.
const NVIDIA_PATIENCE: Duration = Duration::from_secs(4);
/// After this many failures in a row `nvidia-smi` is not asked again.
const NVIDIA_TRIES: u32 = 3;

/// How long to wait for the next look, by how long the run has been
/// going: often at first, less often for a run of hours, so that the
/// record of a day stays small.
fn interval_for(elapsed: Duration) -> Duration {
    match elapsed.as_secs() {
        0..=599 => Duration::from_secs(2),
        600..=3599 => Duration::from_secs(5),
        _ => Duration::from_secs(15),
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct GpuSample {
    pub index: u32,
    /// How busy the GPU is, in percent.
    pub util: Option<f64>,
    /// Memory of the GPU in use, by all programs.
    pub mem_mib: Option<f64>,
    pub mem_total_mib: Option<f64>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct Sample {
    /// Seconds since the run started.
    pub t: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rss_mib: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gpus: Vec<GpuSample>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_mem_run_mib: Option<f64>,
}

impl Sample {
    fn holds_something(&self) -> bool {
        self.cpu.is_some() || self.rss_mib.is_some() || !self.gpus.is_empty()
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct GpuSummary {
    /// How many GPUs were seen.
    pub count: usize,
    /// How busy the GPUs were: the mean over all of them and over the run.
    pub util_mean: Option<f64>,
    /// The busiest any one GPU was seen.
    pub util_peak: Option<f64>,
    /// The most GPU memory seen in use on the machine, all GPUs together.
    pub mem_peak_mib: Option<f64>,
    /// The most GPU memory the processes of the run were seen to hold.
    pub run_mem_peak_mib: Option<f64>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct Summary {
    pub schema: u32,
    /// How many looks the figures are from.
    pub samples: usize,
    /// Mean processor use, in percent of one core.
    pub cpu_mean: Option<f64>,
    pub cpu_peak: Option<f64>,
    /// The most memory the processes of the run were seen to hold.
    pub rss_peak_mib: Option<f64>,
    /// Nothing where no NVIDIA GPU was seen.
    pub gpu: Option<GpuSummary>,
}

impl Summary {
    /// The summary in a line, for a terminal. Only what was seen is said.
    pub fn in_words(&self) -> String {
        let mut parts = Vec::new();
        if let Some(memory) = self.rss_peak_mib {
            parts.push(format!("{memory:.0} MiB of memory at most"));
        }
        if let Some(cpu) = self.cpu_mean {
            parts.push(format!("{cpu:.0}% of one processor core on average"));
        }
        if let Some(gpu) = &self.gpu {
            if let Some(util) = gpu.util_mean {
                let of = if gpu.count == 1 {
                    "the GPU".to_string()
                } else {
                    format!("the {} GPUs", gpu.count)
                };
                parts.push(format!("{of} {util:.0}% busy on average"));
            }
            if let Some(memory) = gpu.run_mem_peak_mib {
                parts.push(format!("{memory:.0} MiB of GPU memory at most"));
            }
        }
        if parts.is_empty() {
            return "nothing could be read".into();
        }
        parts.join(", ")
    }
}

fn higher(peak: &mut Option<f64>, value: f64) {
    if peak.is_none_or(|p| value > p) {
        *peak = Some(value);
    }
}

/// The means and peaks of a run, kept as the looks come in.
#[derive(Default)]
struct Totals {
    samples: usize,
    cpu_sum: f64,
    cpu_count: usize,
    cpu_peak: Option<f64>,
    rss_peak: Option<f64>,
    gpu_count: usize,
    util_sum: f64,
    util_readings: usize,
    util_peak: Option<f64>,
    mem_peak: Option<f64>,
    run_mem_peak: Option<f64>,
}

impl Totals {
    fn add(&mut self, sample: &Sample) {
        self.samples += 1;
        if let Some(cpu) = sample.cpu {
            self.cpu_sum += cpu;
            self.cpu_count += 1;
            higher(&mut self.cpu_peak, cpu);
        }
        if let Some(rss) = sample.rss_mib {
            higher(&mut self.rss_peak, rss);
        }
        self.gpu_count = self.gpu_count.max(sample.gpus.len());
        for gpu in &sample.gpus {
            if let Some(util) = gpu.util {
                self.util_sum += util;
                self.util_readings += 1;
                higher(&mut self.util_peak, util);
            }
        }
        let in_use: Vec<f64> = sample.gpus.iter().filter_map(|gpu| gpu.mem_mib).collect();
        if !in_use.is_empty() {
            higher(&mut self.mem_peak, in_use.iter().sum());
        }
        if let Some(mem) = sample.gpu_mem_run_mib {
            higher(&mut self.run_mem_peak, mem);
        }
    }

    fn summary(&self) -> Option<Summary> {
        if self.samples == 0 {
            return None;
        }
        Some(Summary {
            schema: 1,
            samples: self.samples,
            cpu_mean: (self.cpu_count > 0).then_some(self.cpu_sum / self.cpu_count as f64),
            cpu_peak: self.cpu_peak,
            rss_peak_mib: self.rss_peak,
            gpu: (self.gpu_count > 0).then(|| GpuSummary {
                count: self.gpu_count,
                util_mean: (self.util_readings > 0)
                    .then_some(self.util_sum / self.util_readings as f64),
                util_peak: self.util_peak,
                mem_peak_mib: self.mem_peak,
                run_mem_peak_mib: self.run_mem_peak,
            }),
        })
    }
}

/// The summary of a list of looks.
pub fn summarise(samples: &[Sample]) -> Option<Summary> {
    let mut totals = Totals::default();
    for sample in samples {
        totals.add(sample);
    }
    totals.summary()
}

// ------------------------------------------------------------ processes

/// One process, from its line in /proc.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Process {
    parent: u32,
    /// Processor time it has used, in clock ticks.
    ticks: u64,
    /// Memory it holds in RAM, in pages.
    pages: u64,
}

/// Reads `/proc/<pid>/stat`. The second field is the name of the program
/// in brackets and may itself hold spaces or brackets, so the fields are
/// counted from the last closing bracket.
fn parse_stat(text: &str) -> Option<Process> {
    let after = &text[text.rfind(')')? + 1..];
    let fields: Vec<&str> = after.split_whitespace().collect();
    // After the name: state, parent, ..., utime and stime as the 12th and
    // 13th, ..., the resident pages as the 22nd.
    Some(Process {
        parent: fields.get(1)?.parse().ok()?,
        ticks: fields.get(11)?.parse::<u64>().ok()? + fields.get(12)?.parse::<u64>().ok()?,
        pages: fields.get(21)?.parse().ok()?,
    })
}

/// Processor ticks and resident pages of the process whose /proc stat line
/// this is. For the looks at a machine over SSH, whose /proc is not here.
pub fn ticks_and_pages(stat: &str) -> Option<(u64, u64)> {
    parse_stat(stat).map(|process| (process.ticks, process.pages))
}

/// A process and everything it started that is still there.
#[derive(Debug, PartialEq, Eq)]
struct Tree {
    pids: Vec<u32>,
    ticks: u64,
    pages: u64,
}

/// The process `root` and its descendants, read from `proc_root`, which is
/// /proc anywhere but in a test. Nothing when `root` is not there.
fn tree(proc_root: &Path, root: u32) -> Option<Tree> {
    let mut all: HashMap<u32, Process> = HashMap::new();
    for entry in std::fs::read_dir(proc_root).ok()?.flatten() {
        let Some(pid) = entry
            .file_name()
            .to_str()
            .and_then(|name| name.parse::<u32>().ok())
        else {
            continue;
        };
        // A process can be gone between the listing and the reading.
        if let Some(process) = std::fs::read_to_string(entry.path().join("stat"))
            .ok()
            .as_deref()
            .and_then(parse_stat)
        {
            all.insert(pid, process);
        }
    }
    all.get(&root)?;
    let mut pids = vec![root];
    let mut next = 0;
    while next < pids.len() {
        let parent = pids[next];
        next += 1;
        let mut children: Vec<u32> = all
            .iter()
            .filter(|(pid, process)| process.parent == parent && !pids.contains(pid))
            .map(|(pid, _)| *pid)
            .collect();
        children.sort_unstable();
        pids.extend(children);
    }
    let (ticks, pages) = pids
        .iter()
        .filter_map(|pid| all.get(pid))
        .fold((0, 0), |(ticks, pages), p| {
            (ticks + p.ticks, pages + p.pages)
        });
    Some(Tree { pids, ticks, pages })
}

/// Processor use between two looks, in percent of one core. Nothing when
/// the count went down: a process of the run ended and took its count
/// with it, and what is left says nothing about the time between.
pub fn cpu_percent(before: u64, now: u64, seconds: f64, ticks_per_second: f64) -> Option<f64> {
    if now < before || seconds <= 0.0 || ticks_per_second <= 0.0 {
        return None;
    }
    Some((now - before) as f64 / ticks_per_second / seconds * 100.0)
}

#[cfg(unix)]
fn system_number(name: libc::c_int, otherwise: f64) -> f64 {
    // SAFETY: sysconf reads a constant of the running system and has no
    // other effect.
    let value = unsafe { libc::sysconf(name) };
    if value > 0 {
        value as f64
    } else {
        otherwise
    }
}

#[cfg(unix)]
fn ticks_per_second() -> f64 {
    system_number(libc::_SC_CLK_TCK, 100.0)
}

#[cfg(unix)]
fn page_mib() -> f64 {
    system_number(libc::_SC_PAGESIZE, 4096.0) / (1024.0 * 1024.0)
}

#[cfg(not(unix))]
fn ticks_per_second() -> f64 {
    100.0
}

#[cfg(not(unix))]
fn page_mib() -> f64 {
    4096.0 / (1024.0 * 1024.0)
}

// ------------------------------------------------------------------ GPUs

/// A figure of `nvidia-smi`. It writes "[N/A]" and the like where it has
/// none.
fn figure(field: &str) -> Option<f64> {
    field.trim().parse::<f64>().ok().filter(|v| v.is_finite())
}

/// What `nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total
/// --format=csv,noheader,nounits` printed: one line for each GPU.
pub fn parse_gpus(csv: &str) -> Vec<GpuSample> {
    csv.lines()
        .filter_map(|line| {
            let fields: Vec<&str> = line.split(',').collect();
            Some(GpuSample {
                index: fields.first()?.trim().parse().ok()?,
                util: fields.get(1).and_then(|f| figure(f)),
                mem_mib: fields.get(2).and_then(|f| figure(f)),
                mem_total_mib: fields.get(3).and_then(|f| figure(f)),
            })
        })
        .collect()
}

/// GPU memory held by the processes of a run, or None when the driver
/// lists none of them. In a container or under WSL the driver names
/// processes by numbers this system does not use, or not at all: a run
/// that keeps the GPU busy would otherwise be said to hold 0 MiB.
fn run_gpu_memory(apps: &[(u32, f64)], pids: &[u32]) -> Option<f64> {
    let held: Vec<f64> = apps
        .iter()
        .filter(|(pid, _)| pids.contains(pid))
        .map(|(_, memory)| *memory)
        .collect();
    (!held.is_empty()).then(|| held.iter().fold(0.0, |sum, memory| sum + memory))
}

/// What `nvidia-smi --query-compute-apps=pid,used_memory
/// --format=csv,noheader,nounits` printed: the programs computing on a
/// GPU, each with the GPU memory it holds.
pub fn parse_apps(csv: &str) -> Vec<(u32, f64)> {
    csv.lines()
        .filter_map(|line| {
            let (pid, memory) = line.split_once(',')?;
            Some((pid.trim().parse().ok()?, figure(memory)?))
        })
        .collect()
}

/// Where `nvidia-smi` is, if it is on the path.
fn find_nvidia_smi() -> Option<PathBuf> {
    std::env::split_paths(&std::env::var_os("PATH")?)
        .map(|dir| dir.join("nvidia-smi"))
        .find(|candidate| candidate.is_file())
}

async fn ask_nvidia(program: &Path, query: &str) -> Option<String> {
    let asked = tokio::process::Command::new(program)
        .args([query, "--format=csv,noheader,nounits"])
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .kill_on_drop(true)
        .output();
    let output = tokio::time::timeout(NVIDIA_PATIENCE, asked)
        .await
        .ok()?
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).to_string())
}

// --------------------------------------------------------------- looking

/// Looks at the processes of one run.
struct Sampler {
    root: u32,
    proc_root: PathBuf,
    /// The time and the tick count of the look before.
    before: Option<(Instant, u64)>,
    nvidia: Option<PathBuf>,
    nvidia_failures: u32,
}

impl Sampler {
    fn new(root: u32) -> Self {
        let proc_root = PathBuf::from("/proc");
        // A first reading to measure processor use from.
        let before = tree(&proc_root, root).map(|tree| (Instant::now(), tree.ticks));
        Sampler {
            root,
            proc_root,
            before,
            nvidia: find_nvidia_smi(),
            nvidia_failures: 0,
        }
    }

    async fn look_here(&mut self, t: f64) -> Option<Sample> {
        let mut sample = Sample {
            t,
            cpu: None,
            rss_mib: None,
            gpus: Vec::new(),
            gpu_mem_run_mib: None,
        };
        let now = Instant::now();
        let found = tree(&self.proc_root, self.root);
        if let Some(found) = &found {
            sample.rss_mib = Some(found.pages as f64 * page_mib());
            if let Some((then, ticks)) = self.before {
                sample.cpu = cpu_percent(
                    ticks,
                    found.ticks,
                    now.duration_since(then).as_secs_f64(),
                    ticks_per_second(),
                );
            }
            self.before = Some((now, found.ticks));
        }
        if let Some(program) = self.nvidia.clone() {
            match ask_nvidia(
                &program,
                "--query-gpu=index,utilization.gpu,memory.used,memory.total",
            )
            .await
            {
                Some(answer) => {
                    self.nvidia_failures = 0;
                    sample.gpus = parse_gpus(&answer);
                    if let (false, Some(found)) = (sample.gpus.is_empty(), &found) {
                        if let Some(apps) =
                            ask_nvidia(&program, "--query-compute-apps=pid,used_memory").await
                        {
                            sample.gpu_mem_run_mib =
                                run_gpu_memory(&parse_apps(&apps), &found.pids);
                        }
                    }
                }
                None => {
                    self.nvidia_failures += 1;
                    if self.nvidia_failures >= NVIDIA_TRIES {
                        // It is there and does not answer: no driver, or
                        // no GPU. Asking again every few seconds would
                        // only slow the looks down.
                        self.nvidia = None;
                    }
                }
            }
        }
        sample.holds_something().then_some(sample)
    }
}

/// Whatever takes the looks: this machine's /proc, or a machine over SSH
/// (crate::remote::run).
pub trait Looker: Send + 'static {
    /// A look at the run, `t` seconds after it started. Nothing when
    /// nothing could be read.
    fn look(&mut self, t: f64) -> impl std::future::Future<Output = Option<Sample>> + Send;
}

impl Looker for Sampler {
    async fn look(&mut self, t: f64) -> Option<Sample> {
        self.look_here(t).await
    }
}

/// Looks at the run whose script has the process id `root` until `stop`
/// says the script has ended, writing each look to `dir` and the summary
/// at the end. Returns that summary. A record that cannot be written is
/// gone without: the run matters more than its figures.
pub async fn record(
    root: u32,
    dir: PathBuf,
    started: Instant,
    stop: watch::Receiver<bool>,
) -> Option<Summary> {
    record_with(Sampler::new(root), dir, started, stop).await
}

/// As `record`, with looks taken by `looker`. Looks already in `dir`, from
/// an earlier follower of the same run, count in the summary, and new ones
/// are added after them.
pub async fn record_with<L: Looker>(
    mut looker: L,
    dir: PathBuf,
    started: Instant,
    mut stop: watch::Receiver<bool>,
) -> Option<Summary> {
    let mut totals = Totals::default();
    for sample in read(&dir) {
        totals.add(&sample);
    }
    let mut file: Option<std::fs::File> = None;
    let mut wait = FIRST_AFTER;
    loop {
        tokio::select! {
            _ = tokio::time::sleep(wait) => {}
            _ = stop.changed() => break,
        }
        if *stop.borrow() {
            break;
        }
        if let Some(sample) = looker.look(started.elapsed().as_secs_f64()).await {
            totals.add(&sample);
            if file.is_none() {
                file = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(dir.join(SAMPLES_FILE))
                    .ok();
            }
            if let (Some(file), Ok(line)) = (file.as_mut(), serde_json::to_string(&sample)) {
                // One write per line, so a reader never sees half of one.
                let _ = file.write_all(format!("{line}\n").as_bytes());
            }
        }
        wait = interval_for(started.elapsed());
    }
    let summary = totals.summary()?;
    if let Ok(text) = serde_json::to_string(&summary) {
        let _ = std::fs::write(dir.join(SUMMARY_FILE), text);
    }
    Some(summary)
}

/// The looks of the run whose folder is `dir`. A line that does not parse
/// (the last one of a run that was killed) is skipped.
pub fn read(dir: &Path) -> Vec<Sample> {
    let Ok(text) = std::fs::read_to_string(dir.join(SAMPLES_FILE)) else {
        return Vec::new();
    };
    text.lines()
        .filter_map(|line| serde_json::from_str::<Sample>(line).ok())
        .collect()
}

/// The summary of the run whose folder is `dir`: the one written when it
/// ended, or, for a run that is still going or was killed, one worked out
/// from the looks so far.
pub fn read_summary(dir: &Path) -> Option<Summary> {
    std::fs::read_to_string(dir.join(SUMMARY_FILE))
        .ok()
        .and_then(|text| serde_json::from_str::<Summary>(&text).ok())
        .filter(|summary| summary.schema == 1)
        .or_else(|| summarise(&read(dir)))
}

/// Thins looks to at most `max`, evenly spaced, always keeping the first
/// and the last.
pub fn thin(samples: Vec<Sample>, max: usize) -> Vec<Sample> {
    let max = max.max(2);
    if samples.len() <= max {
        return samples;
    }
    let last = samples.len() - 1;
    let mut kept = Vec::with_capacity(max);
    let mut previous = usize::MAX;
    for i in 0..max {
        let index = i * last / (max - 1);
        if index != previous {
            kept.push(samples[index].clone());
            previous = index;
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stat(name: &str, parent: u32, utime: u64, stime: u64, pages: u64) -> String {
        // The fields of /proc/<pid>/stat, with the ones read here filled in.
        format!(
            "1 ({name}) S {parent} 1 1 0 -1 4194560 100 0 0 0 {utime} {stime} 0 0 20 0 1 0 12345 1000000 {pages} 18446744073709551615 0 0 0 0 0 0 0 0 0 0 0 0 17 0 0 0 0 0 0"
        )
    }

    fn fake_proc(processes: &[(u32, &str, u32, u64, u64, u64)]) -> tempfile::TempDir {
        let tmp = tempfile::tempdir().unwrap();
        for (pid, name, parent, utime, stime, pages) in processes {
            let dir = tmp.path().join(pid.to_string());
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(
                dir.join("stat"),
                stat(name, *parent, *utime, *stime, *pages),
            )
            .unwrap();
        }
        // What else is in /proc is passed over.
        std::fs::create_dir_all(tmp.path().join("self")).unwrap();
        std::fs::write(tmp.path().join("uptime"), "1 1").unwrap();
        tmp
    }

    #[test]
    fn a_line_of_proc_is_read_whatever_the_program_is_called() {
        assert_eq!(
            parse_stat(&stat("python3", 41, 300, 50, 2048)),
            Some(Process {
                parent: 41,
                ticks: 350,
                pages: 2048
            })
        );
        // A name with spaces and brackets in it.
        assert_eq!(
            parse_stat(&stat("my (odd) name) x", 7, 1, 2, 3)),
            Some(Process {
                parent: 7,
                ticks: 3,
                pages: 3
            })
        );
        assert_eq!(parse_stat("not a stat line"), None);
        assert_eq!(parse_stat("1 (short) S 1"), None);
    }

    #[test]
    fn a_run_is_its_script_and_everything_that_started() {
        let proc_root = fake_proc(&[
            (100, "python3", 50, 300, 50, 1000),
            (101, "pt_data_worker", 100, 100, 0, 500),
            (102, "pt_data_worker", 100, 100, 0, 500),
            (103, "sh", 101, 1, 1, 10),
            // Not of the run.
            (50, "zernel", 1, 9, 9, 99),
            (200, "other", 1, 999, 999, 9999),
        ]);
        let found = tree(proc_root.path(), 100).unwrap();
        assert_eq!(found.pids, [100, 101, 102, 103]);
        assert_eq!(found.ticks, 350 + 100 + 100 + 2);
        assert_eq!(found.pages, 1000 + 500 + 500 + 10);
        assert_eq!(
            tree(proc_root.path(), 12345),
            None,
            "a process that is gone"
        );
    }

    #[test]
    fn processor_use_is_in_percent_of_one_core() {
        // 400 ticks at 100 a second, over two seconds: two cores kept busy.
        assert_eq!(cpu_percent(1000, 1400, 2.0, 100.0), Some(200.0));
        assert_eq!(cpu_percent(1000, 1000, 2.0, 100.0), Some(0.0));
        // A worker ended and took its count with it.
        assert_eq!(cpu_percent(1400, 1000, 2.0, 100.0), None);
        assert_eq!(cpu_percent(1000, 1400, 0.0, 100.0), None);
    }

    #[test]
    fn what_nvidia_smi_prints_is_read_and_its_gaps_are_kept_as_gaps() {
        let gpus = parse_gpus("0, 93, 10240, 24564\n1, [N/A], 12, 24564\n\nnot a line\n");
        assert_eq!(
            gpus,
            [
                GpuSample {
                    index: 0,
                    util: Some(93.0),
                    mem_mib: Some(10240.0),
                    mem_total_mib: Some(24564.0)
                },
                GpuSample {
                    index: 1,
                    util: None,
                    mem_mib: Some(12.0),
                    mem_total_mib: Some(24564.0)
                },
            ]
        );
        assert!(parse_gpus("").is_empty());
        assert_eq!(
            parse_apps("4242, 9800\n4300, [N/A]\n77, 512\n"),
            [(4242, 9800.0), (77, 512.0)]
        );
    }

    #[test]
    fn gpu_memory_of_a_run_is_unknown_when_none_of_its_processes_is_listed() {
        let apps = [(4242, 9800.0), (77, 512.0)];
        assert_eq!(run_gpu_memory(&apps, &[4242, 4243]), Some(9800.0));
        assert_eq!(run_gpu_memory(&apps, &[4242, 77]), Some(10312.0));
        // In a container the driver names processes the run cannot see:
        // that is not "0 MiB" (it used to print as "-0 MiB").
        assert_eq!(run_gpu_memory(&apps, &[12]), None);
        assert_eq!(run_gpu_memory(&[], &[12]), None);
    }

    fn sample(t: f64, cpu: Option<f64>, rss: Option<f64>, gpus: &[(f64, f64)]) -> Sample {
        Sample {
            t,
            cpu,
            rss_mib: rss,
            gpus: gpus
                .iter()
                .enumerate()
                .map(|(index, (util, mem))| GpuSample {
                    index: index as u32,
                    util: Some(*util),
                    mem_mib: Some(*mem),
                    mem_total_mib: Some(24564.0),
                })
                .collect(),
            gpu_mem_run_mib: gpus.first().map(|first| first.1 - 100.0),
        }
    }

    #[test]
    fn the_summary_is_means_and_peaks_of_what_was_seen() {
        assert_eq!(summarise(&[]), None);
        let without_gpu = summarise(&[
            sample(1.0, Some(100.0), Some(200.0), &[]),
            sample(3.0, None, Some(900.0), &[]),
            sample(5.0, Some(300.0), Some(500.0), &[]),
        ])
        .unwrap();
        assert_eq!(without_gpu.samples, 3);
        assert_eq!(
            without_gpu.cpu_mean,
            Some(200.0),
            "a look without a figure is not a zero"
        );
        assert_eq!(without_gpu.cpu_peak, Some(300.0));
        assert_eq!(without_gpu.rss_peak_mib, Some(900.0));
        assert_eq!(
            without_gpu.gpu, None,
            "no GPU seen is no GPU summary, not zeros"
        );

        let with_gpus = summarise(&[
            sample(
                1.0,
                Some(100.0),
                Some(200.0),
                &[(80.0, 1000.0), (20.0, 500.0)],
            ),
            sample(
                3.0,
                Some(100.0),
                Some(200.0),
                &[(100.0, 3000.0), (0.0, 500.0)],
            ),
        ])
        .unwrap();
        let gpu = with_gpus.gpu.unwrap();
        assert_eq!(gpu.count, 2);
        assert_eq!(gpu.util_mean, Some(50.0));
        assert_eq!(gpu.util_peak, Some(100.0));
        assert_eq!(gpu.mem_peak_mib, Some(3500.0));
        assert_eq!(gpu.run_mem_peak_mib, Some(2900.0));
    }

    #[test]
    fn the_summary_in_words_says_only_what_was_seen() {
        let seen = summarise(&[sample(1.0, Some(187.4), Some(812.3), &[(93.0, 9900.0)])]).unwrap();
        assert_eq!(
            seen.in_words(),
            "812 MiB of memory at most, 187% of one processor core on average, the GPU 93% busy on average, 9800 MiB of GPU memory at most"
        );
        let little = summarise(&[sample(1.0, None, Some(40.0), &[])]).unwrap();
        assert_eq!(little.in_words(), "40 MiB of memory at most");
    }

    #[test]
    fn looks_are_kept_as_lines_and_read_back() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(read(tmp.path()).is_empty());
        assert_eq!(read_summary(tmp.path()), None);
        let samples = [
            sample(1.0, Some(50.0), Some(100.0), &[]),
            sample(3.0, Some(150.0), Some(300.0), &[(70.0, 2000.0)]),
        ];
        let mut text: String = samples
            .iter()
            .map(|s| serde_json::to_string(s).unwrap() + "\n")
            .collect();
        // What is not there is left out of a line, not written as null.
        assert!(!text.lines().next().unwrap().contains("gpus"));
        text.push_str("{\"t\": 5.0, \"cpu\"");
        std::fs::write(tmp.path().join(SAMPLES_FILE), text).unwrap();
        assert_eq!(read(tmp.path()), samples, "half a last line is passed over");

        // A run that was killed has no summary file: it is worked out.
        let worked_out = read_summary(tmp.path()).unwrap();
        assert_eq!(worked_out.samples, 2);
        assert_eq!(worked_out.cpu_mean, Some(100.0));
        // The file written at the end of a run is taken as it is.
        let kept = Summary {
            samples: 40,
            ..worked_out.clone()
        };
        std::fs::write(
            tmp.path().join(SUMMARY_FILE),
            serde_json::to_string(&kept).unwrap(),
        )
        .unwrap();
        assert_eq!(read_summary(tmp.path()), Some(kept));
    }

    #[test]
    fn looks_come_less_often_as_a_run_goes_on() {
        assert_eq!(interval_for(Duration::from_secs(30)).as_secs(), 2);
        assert_eq!(interval_for(Duration::from_secs(1200)).as_secs(), 5);
        assert_eq!(interval_for(Duration::from_secs(7200)).as_secs(), 15);
    }

    #[test]
    fn a_long_record_is_thinned_keeping_both_ends() {
        let samples: Vec<Sample> = (0..100)
            .map(|i| sample(i as f64, Some(1.0), None, &[]))
            .collect();
        let thinned = thin(samples.clone(), 10);
        assert_eq!(thinned.len(), 10);
        assert_eq!(thinned[0].t, 0.0);
        assert_eq!(thinned[9].t, 99.0);
        assert_eq!(thin(samples.clone(), 500).len(), 100);
    }

    /// The whole of it against a real process, where there is a /proc.
    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn a_process_that_works_is_seen_working() {
        let mut child = tokio::process::Command::new("sh")
            .args(["-c", "while :; do :; done"])
            .spawn()
            .unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let (stop, stopped) = watch::channel(false);
        let looking = tokio::spawn(record(
            child.id().unwrap(),
            tmp.path().to_path_buf(),
            Instant::now(),
            stopped,
        ));
        tokio::time::sleep(Duration::from_millis(2600)).await;
        child.start_kill().ok();
        child.wait().await.unwrap();
        stop.send(true).unwrap();
        let summary = looking.await.unwrap().expect("at least one look");
        assert!(summary.samples >= 1);
        assert!(summary.rss_peak_mib.unwrap() > 0.0);
        assert!(summary.cpu_peak.unwrap() > 20.0, "{summary:?}");
        assert_eq!(read(tmp.path()).len(), summary.samples);
        // The summary on disk is the same one. Its figures went through
        // text and back, which can move the last digit of a number.
        let kept = read_summary(tmp.path()).expect("a summary was written");
        assert_eq!(kept.samples, summary.samples);
        assert_eq!(kept.gpu, summary.gpu);
        for (kept, seen) in [
            (kept.cpu_mean, summary.cpu_mean),
            (kept.cpu_peak, summary.cpu_peak),
            (kept.rss_peak_mib, summary.rss_peak_mib),
        ] {
            assert!(
                (kept.unwrap() - seen.unwrap()).abs() < 1e-9,
                "{kept:?} {seen:?}"
            );
        }
    }
}
