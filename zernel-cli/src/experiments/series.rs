// Copyright (C) 2026 Dyber, Inc. — Proprietary

//! The metric history of a run.
//!
//! `zernel run` reads metrics out of what the script prints. The store keeps
//! only the latest value of each. This file keeps every reading, one JSON
//! object per line, next to the run's log:
//!
//! ```text
//! ~/.zernel/experiments/<id>/metrics.jsonl
//! {"t":12.4,"values":{"loss":1.93,"step":40.0}}
//! ```
//!
//! `t` is seconds since the run started.
//!
//! JSON has no NaN and no infinity. A reading that was one of them is kept
//! by name in `not_numbers`, so that the history says when a loss stopped
//! being a number:
//!
//! ```text
//! {"t":40.2,"values":{"step":120.0},"not_numbers":["loss"]}
//! ```

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::path::Path;

pub const FILE_NAME: &str = "metrics.jsonl";

/// What the script printed at one moment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Point {
    /// Seconds since the run started.
    pub t: f64,
    pub values: BTreeMap<String, f64>,
    /// Metrics printed at this moment as NaN or infinity, by name.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub not_numbers: Vec<String>,
}

/// Appends readings to a run's history as they arrive.
pub struct Writer {
    file: std::fs::File,
}

impl Writer {
    pub fn create(dir: &Path) -> std::io::Result<Self> {
        let file = std::fs::File::create(dir.join(FILE_NAME))?;
        Ok(Self { file })
    }

    /// Goes on with the history a run has, for a run on a machine that is
    /// followed again.
    pub fn append_to(dir: &Path) -> std::io::Result<Self> {
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join(FILE_NAME))?;
        Ok(Self { file })
    }

    /// Adds one reading. Values JSON cannot hold (NaN, infinity) are kept by
    /// name only.
    pub fn append(&mut self, t: f64, values: &HashMap<String, f64>) -> std::io::Result<()> {
        let mut not_numbers: Vec<String> = values
            .iter()
            .filter(|(_, v)| !v.is_finite())
            .map(|(k, _)| k.clone())
            .collect();
        not_numbers.sort();
        let values: BTreeMap<String, f64> = values
            .iter()
            .filter(|(_, v)| v.is_finite())
            .map(|(k, v)| (k.clone(), *v))
            .collect();
        if (values.is_empty() && not_numbers.is_empty()) || !t.is_finite() {
            return Ok(());
        }
        let line = serde_json::to_string(&Point {
            t,
            values,
            not_numbers,
        })?;
        // One write per line, so a reader never sees half of one unless the
        // run is killed in the middle of it.
        self.file.write_all(format!("{line}\n").as_bytes())
    }
}

/// Reads a run's history. A run that has none gives an empty list, and a
/// line that does not parse (the last one of a killed run) is skipped.
pub fn read(dir: &Path) -> Vec<Point> {
    let Ok(text) = std::fs::read_to_string(dir.join(FILE_NAME)) else {
        return Vec::new();
    };
    text.lines()
        .filter_map(|line| serde_json::from_str::<Point>(line).ok())
        .collect()
}

/// Thins a history to at most `max` points, evenly spaced, always keeping
/// the first and the last.
pub fn thin(points: Vec<Point>, max: usize) -> Vec<Point> {
    let max = max.max(2);
    if points.len() <= max {
        return points;
    }
    let last = points.len() - 1;
    let mut kept = Vec::with_capacity(max);
    let mut previous = usize::MAX;
    for i in 0..max {
        let index = i * last / (max - 1);
        if index != previous {
            kept.push(points[index].clone());
            previous = index;
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(t: f64) -> Point {
        Point {
            t,
            values: BTreeMap::from([("loss".to_string(), 1.0 / (t + 1.0))]),
            not_numbers: Vec::new(),
        }
    }

    #[test]
    fn written_points_are_read_back() {
        let dir = tempfile::tempdir().unwrap();
        let mut writer = Writer::create(dir.path()).unwrap();
        writer
            .append(0.5, &HashMap::from([("loss".to_string(), 2.0)]))
            .unwrap();
        writer
            .append(
                1.5,
                &HashMap::from([("loss".to_string(), 1.0), ("step".to_string(), 10.0)]),
            )
            .unwrap();

        let points = read(dir.path());
        assert_eq!(points.len(), 2);
        assert_eq!(points[0].t, 0.5);
        assert_eq!(points[1].values["step"], 10.0);
    }

    #[test]
    fn values_json_cannot_hold_are_kept_by_name() {
        let dir = tempfile::tempdir().unwrap();
        let mut writer = Writer::create(dir.path()).unwrap();
        writer
            .append(
                1.0,
                &HashMap::from([("loss".to_string(), f64::NAN), ("step".to_string(), 3.0)]),
            )
            .unwrap();
        writer
            .append(2.0, &HashMap::from([("loss".to_string(), f64::INFINITY)]))
            .unwrap();

        let text = std::fs::read_to_string(dir.path().join(FILE_NAME)).unwrap();
        assert!(!text.contains("null") && !text.contains("NaN"), "{text}");
        let points = read(dir.path());
        assert_eq!(points.len(), 2);
        assert!(!points[0].values.contains_key("loss"));
        assert_eq!(points[0].values["step"], 3.0);
        assert_eq!(points[0].not_numbers, ["loss"]);
        assert!(points[1].values.is_empty());
        assert_eq!(points[1].not_numbers, ["loss"]);
    }

    #[test]
    fn a_history_written_before_not_numbers_were_kept_is_read() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join(FILE_NAME),
            "{\"t\":1.0,\"values\":{\"loss\":0.5}}\n",
        )
        .unwrap();
        let points = read(dir.path());
        assert_eq!(points[0].values["loss"], 0.5);
        assert!(points[0].not_numbers.is_empty());
        // And a point with none writes as it did.
        assert_eq!(
            serde_json::to_string(&points[0]).unwrap(),
            "{\"t\":1.0,\"values\":{\"loss\":0.5}}"
        );
    }

    #[test]
    fn a_run_without_history_reads_as_empty() {
        let dir = tempfile::tempdir().unwrap();
        assert!(read(dir.path()).is_empty());
    }

    #[test]
    fn a_half_written_last_line_is_skipped() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join(FILE_NAME),
            "{\"t\":1.0,\"values\":{\"loss\":0.5}}\n{\"t\":2.0,\"val",
        )
        .unwrap();
        assert_eq!(read(dir.path()).len(), 1);
    }

    #[test]
    fn thinning_keeps_the_ends_and_the_limit() {
        let points: Vec<Point> = (0..1000).map(|i| point(i as f64)).collect();
        let thinned = thin(points, 100);
        assert_eq!(thinned.len(), 100);
        assert_eq!(thinned.first().unwrap().t, 0.0);
        assert_eq!(thinned.last().unwrap().t, 999.0);
        assert!(thinned.windows(2).all(|w| w[0].t < w[1].t));
    }

    #[test]
    fn a_short_history_is_not_thinned() {
        let points: Vec<Point> = (0..5).map(|i| point(i as f64)).collect();
        assert_eq!(thin(points.clone(), 100), points);
    }
}
