// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! Where and from what a run was started: `context.json` in the folder of
//! the run, written by `zernel run` before the script starts.
//!
//! The record of a run says what it measured. This says which folder it
//! ran in and what the script was, byte for byte. `zernel model save`
//! uses it to tell which run wrote a checkpoint, and puts the hash of the
//! script into the statement it signs.

use crate::pqc::ossl::{self, Hash};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

const FILE: &str = "context.json";

#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq, Eq)]
pub struct Context {
    pub schema: u32,
    /// The folder the run was started in.
    #[serde(default)]
    pub cwd: Option<String>,
    /// The script, with the folder it is in.
    #[serde(default)]
    pub script_path: Option<String>,
    /// SHA-256 of the script as it was when the run started.
    #[serde(default)]
    pub script_sha256: Option<String>,
    /// Whether files that git tracks had changes that were not committed.
    /// Nothing where the folder is not a git checkout.
    #[serde(default)]
    pub git_dirty: Option<bool>,
    /// What scheduled the CPUs when the run started: "zernel" when
    /// Zernel's policy was on and the run had a scope of its own for it,
    /// "kernel" otherwise. Nothing for runs from before this was recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_scheduler: Option<String>,
    /// The systemd scope the run's processes were in, if it had one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
}

/// What can be told about a run of `script` started in `cwd`.
pub fn capture(script: &str, cwd: &Path) -> Context {
    let cwd = std::fs::canonicalize(cwd).unwrap_or_else(|_| cwd.to_path_buf());
    let script_path = std::fs::canonicalize(cwd.join(script)).ok();
    let script_sha256 = script_path
        .as_deref()
        .and_then(|path| std::fs::read(path).ok())
        .and_then(|bytes| ossl::hash(Hash::Sha256, &bytes).ok())
        .map(|digest| ossl::hex(&digest));
    Context {
        schema: 1,
        cwd: Some(cwd.display().to_string()),
        script_path: script_path.map(|p| p.display().to_string()),
        script_sha256,
        git_dirty: git_dirty(&cwd),
        cpu_scheduler: None,
        scope: None,
    }
}

/// True when tracked files differ from the last commit. Files git does
/// not track are left out: the outputs of a run are among them, and would
/// make every folder look changed.
fn git_dirty(cwd: &Path) -> Option<bool> {
    let output = std::process::Command::new("git")
        .args(["status", "--porcelain", "--untracked-files=no"])
        .current_dir(cwd)
        .stdin(std::process::Stdio::null())
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| !output.stdout.iter().all(u8::is_ascii_whitespace))
}

pub fn write(dir: &Path, context: &Context) -> std::io::Result<()> {
    let text = serde_json::to_string(context).map_err(std::io::Error::other)?;
    std::fs::write(dir.join(FILE), text)
}

/// The context of the run whose folder is `dir`. Runs from before this
/// was written have none.
pub fn read(dir: &Path) -> Option<Context> {
    let text = std::fs::read_to_string(dir.join(FILE)).ok()?;
    let context: Context = serde_json::from_str(&text).ok()?;
    (context.schema == 1).then_some(context)
}

impl Context {
    /// The folder the run was started in, if it was noted.
    pub fn folder(&self) -> Option<PathBuf> {
        self.cwd.as_deref().map(PathBuf::from)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_script_is_hashed_as_it_is_and_the_folder_noted() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("train.py"), b"print('loss: 1')\n").unwrap();
        let context = capture("train.py", tmp.path());
        assert_eq!(context.schema, 1);
        // What `sha256sum train.py` prints for these bytes.
        assert_eq!(
            context.script_sha256.as_deref(),
            Some("28610081662503587ef0eb8c5a70373be903371ebbcc7f2847dae89555530abe")
        );
        let folder = context.folder().unwrap();
        assert_eq!(folder, std::fs::canonicalize(tmp.path()).unwrap());
        assert!(context.script_path.unwrap().ends_with("train.py"));

        // Another script, another hash.
        std::fs::write(tmp.path().join("train.py"), b"print('loss: 2')\n").unwrap();
        assert_ne!(
            capture("train.py", tmp.path()).script_sha256,
            context.script_sha256
        );
    }

    #[test]
    fn a_script_that_is_not_there_leaves_the_hash_out() {
        let tmp = tempfile::tempdir().unwrap();
        let context = capture("missing.py", tmp.path());
        assert!(context.script_sha256.is_none());
        assert!(context.script_path.is_none());
        assert!(context.cwd.is_some());
    }

    #[test]
    fn it_is_read_back_and_an_unknown_one_is_not() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(read(tmp.path()).is_none());
        let context = Context {
            schema: 1,
            cwd: Some("/work/project".into()),
            script_path: Some("/work/project/train.py".into()),
            script_sha256: Some("ab".repeat(32)),
            git_dirty: Some(true),
            ..Default::default()
        };
        write(tmp.path(), &context).unwrap();
        assert_eq!(read(tmp.path()), Some(context));
        std::fs::write(tmp.path().join(FILE), r#"{"schema": 2, "cwd": "/x"}"#).unwrap();
        assert!(read(tmp.path()).is_none());
        std::fs::write(tmp.path().join(FILE), "not json").unwrap();
        assert!(read(tmp.path()).is_none());
    }
}
