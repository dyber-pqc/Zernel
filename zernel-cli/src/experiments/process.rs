// Copyright (C) 2026 Dyber, Inc. — Proprietary

//! Whether the `zernel run` behind a record is still there.
//!
//! A run that is killed, or whose machine loses power, never gets to mark
//! its record finished, and would read as "Running" for ever. So each run
//! leaves a marker next to its log while it is alive:
//!
//! ```text
//! ~/.zernel/experiments/<id>/run.json
//! {"pid":4242,"started":887766}
//! ```
//!
//! `started` is the start time of the process, from /proc. It tells this
//! process from a later one that was given the same pid.

use serde::{Deserialize, Serialize};
use std::path::Path;

pub const FILE_NAME: &str = "run.json";

#[derive(Debug, Serialize, Deserialize)]
struct Marker {
    pid: u32,
    started: Option<u64>,
}

/// Leaves the marker of this process in the folder of a run.
pub fn mark(dir: &Path) -> std::io::Result<()> {
    let pid = std::process::id();
    let marker = Marker {
        pid,
        started: start_time(pid),
    };
    std::fs::write(dir.join(FILE_NAME), serde_json::to_string(&marker)?)
}

/// Removes the marker when the run has finished.
pub fn clear(dir: &Path) {
    let _ = std::fs::remove_file(dir.join(FILE_NAME));
}

/// True while the process that left the marker is still running. A folder
/// with no marker, or one that cannot be read, counts as not running.
pub fn alive(dir: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(dir.join(FILE_NAME)) else {
        return false;
    };
    let Ok(marker) = serde_json::from_str::<Marker>(&text) else {
        return false;
    };
    still_there(&marker)
}

#[cfg(target_os = "linux")]
fn start_time(pid: u32) -> Option<u64> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // The second field is the program name in brackets and may itself hold
    // spaces or brackets, so count from the last closing bracket. The start
    // time is field 22, the 20th after the name.
    let rest = &stat[stat.rfind(')')? + 1..];
    rest.split_whitespace().nth(19)?.parse().ok()
}

#[cfg(not(target_os = "linux"))]
fn start_time(_pid: u32) -> Option<u64> {
    None
}

#[cfg(target_os = "linux")]
fn still_there(marker: &Marker) -> bool {
    match (start_time(marker.pid), marker.started) {
        (Some(now), Some(then)) => now == then,
        (Some(_), None) => true,
        (None, _) => false,
    }
}

/// Other systems give no cheap way to ask, so the status in the record
/// stands there.
#[cfg(not(target_os = "linux"))]
fn still_there(_marker: &Marker) -> bool {
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn this_process_counts_as_running() {
        let dir = tempfile::tempdir().unwrap();
        mark(dir.path()).unwrap();
        assert!(alive(dir.path()));
    }

    #[test]
    fn no_marker_means_not_running() {
        let dir = tempfile::tempdir().unwrap();
        assert!(!alive(dir.path()));
        mark(dir.path()).unwrap();
        clear(dir.path());
        assert!(!alive(dir.path()));
    }

    #[test]
    fn an_unreadable_marker_means_not_running() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(FILE_NAME), "not json").unwrap();
        assert!(!alive(dir.path()));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_process_that_is_gone_is_not_running() {
        let dir = tempfile::tempdir().unwrap();
        // No process has this pid: the limit of the kernel is far below it.
        std::fs::write(
            dir.path().join(FILE_NAME),
            r#"{"pid":4294967294,"started":1}"#,
        )
        .unwrap();
        assert!(!alive(dir.path()));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_later_process_with_the_same_pid_is_not_the_run() {
        let dir = tempfile::tempdir().unwrap();
        let pid = std::process::id();
        let other_start = start_time(pid).unwrap() + 1;
        std::fs::write(
            dir.path().join(FILE_NAME),
            format!(r#"{{"pid":{pid},"started":{other_start}}}"#),
        )
        .unwrap();
        assert!(!alive(dir.path()));
    }
}
