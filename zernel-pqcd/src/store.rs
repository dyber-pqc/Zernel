// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! What the daemon remembers: every scan, and every change it made or
//! tried to make. One SQLite file under `/var/lib/zernel-pqcd`.

use crate::model::Report;
use anyhow::{Context, Result};
use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Mutex;

/// Scans kept. Older ones are dropped.
const KEPT_SCANS: i64 = 500;

/// One fix applied or taken out, or one attempt at it that failed.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct Action {
    pub at: String,
    pub fix: String,
    /// "apply" or "revert".
    pub action: String,
    /// The user who asked for it.
    pub uid: u32,
    pub ok: bool,
    pub message: String,
}

/// The score of one past scan.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct ScorePoint {
    pub at: String,
    pub score: u32,
    pub findings: u32,
    pub protected: u32,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct History {
    /// Newest first.
    pub scores: Vec<ScorePoint>,
    /// Newest first.
    pub actions: Vec<Action>,
}

pub struct Store {
    db: Mutex<Connection>,
}

impl Store {
    pub fn open(path: &Path) -> Result<Store> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)
                .with_context(|| format!("cannot create {}", dir.display()))?;
        }
        let db =
            Connection::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        Store::prepare(db)
    }

    pub fn in_memory() -> Result<Store> {
        Store::prepare(Connection::open_in_memory()?)
    }

    fn prepare(db: Connection) -> Result<Store> {
        db.execute_batch(
            "CREATE TABLE IF NOT EXISTS scans (
                 id INTEGER PRIMARY KEY,
                 at TEXT NOT NULL,
                 score INTEGER NOT NULL,
                 findings INTEGER NOT NULL,
                 protected INTEGER NOT NULL,
                 report TEXT NOT NULL
             );
             CREATE TABLE IF NOT EXISTS actions (
                 id INTEGER PRIMARY KEY,
                 at TEXT NOT NULL,
                 fix TEXT NOT NULL,
                 action TEXT NOT NULL,
                 uid INTEGER NOT NULL,
                 ok INTEGER NOT NULL,
                 message TEXT NOT NULL
             );
             PRAGMA user_version = 1;",
        )?;
        Ok(Store { db: Mutex::new(db) })
    }

    pub fn save_report(&self, report: &Report) -> Result<()> {
        let db = self.db.lock().unwrap();
        db.execute(
            "INSERT INTO scans (at, score, findings, protected, report) VALUES (?1, ?2, ?3, ?4, ?5)",
            params![
                report.scanned_at,
                report.score.value,
                report.counts.findings,
                report.counts.protected,
                serde_json::to_string(report)?
            ],
        )?;
        db.execute(
            "DELETE FROM scans WHERE id <= (SELECT MAX(id) FROM scans) - ?1",
            params![KEPT_SCANS],
        )?;
        Ok(())
    }

    /// The newest scan, if there has been one.
    pub fn latest_report(&self) -> Result<Option<Report>> {
        let db = self.db.lock().unwrap();
        let text: Option<String> = db
            .query_row(
                "SELECT report FROM scans ORDER BY id DESC LIMIT 1",
                [],
                |row| row.get(0),
            )
            .optional()?;
        match text {
            // A report written by a newer version than this one reads as
            // no report: the caller scans again.
            Some(text) => Ok(serde_json::from_str(&text).ok()),
            None => Ok(None),
        }
    }

    pub fn record_action(&self, action: &Action) -> Result<()> {
        let db = self.db.lock().unwrap();
        db.execute(
            "INSERT INTO actions (at, fix, action, uid, ok, message) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![action.at, action.fix, action.action, action.uid, action.ok, action.message],
        )?;
        Ok(())
    }

    pub fn history(&self, limit: u32) -> Result<History> {
        let db = self.db.lock().unwrap();
        let limit = limit.clamp(1, 1000);
        let scores = db
            .prepare("SELECT at, score, findings, protected FROM scans ORDER BY id DESC LIMIT ?1")?
            .query_map(params![limit], |row| {
                Ok(ScorePoint {
                    at: row.get(0)?,
                    score: row.get(1)?,
                    findings: row.get(2)?,
                    protected: row.get(3)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let actions = db
            .prepare(
                "SELECT at, fix, action, uid, ok, message FROM actions ORDER BY id DESC LIMIT ?1",
            )?
            .query_map(params![limit], |row| {
                Ok(Action {
                    at: row.get(0)?,
                    fix: row.get(1)?,
                    action: row.get(2)?,
                    uid: row.get(3)?,
                    ok: row.get(4)?,
                    message: row.get(5)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(History { scores, actions })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{counts, score, REPORT_VERSION};

    fn report(at: &str) -> Report {
        Report {
            version: REPORT_VERSION,
            scanned_at: at.into(),
            hostname: "zernel".into(),
            score: score(&[]),
            counts: counts(&[], &[], chrono::Utc::now()),
            findings: vec![],
            assets: vec![],
        }
    }

    #[test]
    fn scans_and_actions_are_kept_newest_first() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("state/pqcd.db");
        {
            let store = Store::open(&path).unwrap();
            assert!(store.latest_report().unwrap().is_none());
            store.save_report(&report("2026-11-10T10:00:00Z")).unwrap();
            store.save_report(&report("2026-11-10T11:00:00Z")).unwrap();
            store
                .record_action(&Action {
                    at: "2026-11-10T11:05:00Z".into(),
                    fix: "ssh-server-pq-kex".into(),
                    action: "apply".into(),
                    uid: 1000,
                    ok: true,
                    message: "done".into(),
                })
                .unwrap();
        }
        // It is all still there after the daemon restarts.
        let store = Store::open(&path).unwrap();
        assert_eq!(
            store.latest_report().unwrap().unwrap().scanned_at,
            "2026-11-10T11:00:00Z"
        );
        let history = store.history(10).unwrap();
        assert_eq!(history.scores.len(), 2);
        assert_eq!(history.scores[0].at, "2026-11-10T11:00:00Z");
        assert_eq!(
            (
                history.actions.len(),
                history.actions[0].uid,
                history.actions[0].ok
            ),
            (1, 1000, true)
        );
        assert_eq!(store.history(1).unwrap().scores.len(), 1);
    }

    #[test]
    fn old_scans_are_dropped() {
        let store = Store::in_memory().unwrap();
        for n in 0..(KEPT_SCANS + 20) {
            store.save_report(&report(&format!("scan {n}"))).unwrap();
        }
        let history = store.history(1000).unwrap();
        assert_eq!(history.scores.len() as i64, KEPT_SCANS);
        assert_eq!(history.scores[0].at, format!("scan {}", KEPT_SCANS + 19));
    }
}
