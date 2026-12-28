// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! The files a run wrote.
//!
//! When a run ends, `zernel run` looks through the folder it was started
//! in for files that were written while it was going, and keeps the list
//! beside the record:
//!
//! ```text
//! ~/.zernel/experiments/<id>/outputs.json
//! {"schema":1,"truncated":false,"files":[
//!   {"path":"models/starter.pt","size_bytes":5632,"written_at":"2026-11-12T05:21:26Z","checkpoint":true}]}
//! ```
//!
//! It is a look at the folder, not a trace of the script: a file another
//! program wrote there during the run is listed too, and a file the
//! script wrote somewhere else is not. The look is bounded, so that a run
//! started in a home folder does not end with a walk through all of it,
//! and `truncated` says when a bound was reached.

use serde::{Deserialize, Serialize};
use std::path::Path;
use std::time::{Duration, Instant, SystemTime};

pub const FILE_NAME: &str = "outputs.json";

/// The most files that are listed.
const MAX_FILES: usize = 200;
/// The most files and folders that are looked at.
const MAX_VISITED: usize = 50_000;
/// How many folders deep the look goes.
const MAX_DEPTH: usize = 8;
/// How long the look may take.
const BUDGET: Duration = Duration::from_secs(3);

/// Endings of files that hold model weights.
const CHECKPOINT_ENDINGS: [&str; 12] = [
    "pt",
    "pth",
    "ckpt",
    "safetensors",
    "bin",
    "onnx",
    "gguf",
    "h5",
    "keras",
    "pkl",
    "joblib",
    "npz",
];

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct Output {
    /// Where the file is, from the folder the run was started in.
    pub path: String,
    pub size_bytes: u64,
    pub written_at: String,
    /// True when the name of the file ends as model weights do.
    pub checkpoint: bool,
    /// For a file a run wrote on a machine: whether a copy is in the
    /// folder here. Worked out when the list is shown, never kept.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub here: Option<bool>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct Outputs {
    pub schema: u32,
    /// True when a bound was reached and files may be missing here.
    pub truncated: bool,
    pub files: Vec<Output>,
    /// The machine the files are on, for a run that ran on one: they stay
    /// there until fetched. Nothing for a run on this computer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub machine: Option<String>,
}

/// A list of files in the order they are shown, cut to the most that are
/// kept: what looks like weights first, the largest first among those.
pub fn listed(mut files: Vec<Output>, mut truncated: bool, machine: Option<String>) -> Outputs {
    files.sort_by(|a, b| {
        b.checkpoint
            .cmp(&a.checkpoint)
            .then(b.size_bytes.cmp(&a.size_bytes))
            .then(a.path.cmp(&b.path))
    });
    if files.len() > MAX_FILES {
        files.truncate(MAX_FILES);
        truncated = true;
    }
    Outputs {
        schema: 1,
        truncated,
        files,
        machine,
    }
}

/// True for a name that ends as model weights do.
pub fn looks_like_checkpoint(name: &str) -> bool {
    name.rsplit_once('.').is_some_and(|(stem, ending)| {
        !stem.is_empty()
            && CHECKPOINT_ENDINGS
                .iter()
                .any(|known| ending.eq_ignore_ascii_case(known))
    })
}

/// Folders that hold no output of a run: hidden ones, caches, and the
/// packages of Python and Node.
fn skipped(name: &str, dir: &Path) -> bool {
    name.starts_with('.')
        || matches!(name, "__pycache__" | "node_modules" | "site-packages")
        // A virtual environment, whatever it is called.
        || dir.join("pyvenv.cfg").is_file()
}

struct Walk {
    started: SystemTime,
    ended: SystemTime,
    deadline: Instant,
    visited: usize,
    /// The look has reached the most it may visit, or its time is up.
    stopped: bool,
    /// Something was not looked at: the look stopped, or a folder was
    /// too deep. The second does not end the look.
    truncated: bool,
    files: Vec<Output>,
}

impl Walk {
    fn over_a_bound(&mut self) -> bool {
        if self.visited >= MAX_VISITED || Instant::now() >= self.deadline {
            self.stopped = true;
            self.truncated = true;
        }
        self.stopped
    }

    fn folder(&mut self, root: &Path, dir: &Path, depth: usize) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let mut entries: Vec<_> = entries.flatten().collect();
        entries.sort_by_key(|entry| entry.file_name());
        for entry in entries {
            if self.over_a_bound() {
                return;
            }
            self.visited += 1;
            // Links are not followed: they can lead out of the folder, or
            // back into it.
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().to_string();
            if kind.is_dir() {
                if skipped(&name, &path) {
                    continue;
                }
                if depth >= MAX_DEPTH {
                    self.truncated = true;
                    continue;
                }
                self.folder(root, &path, depth + 1);
            } else if kind.is_file() {
                let Ok(meta) = entry.metadata() else {
                    continue;
                };
                let Ok(written) = meta.modified() else {
                    continue;
                };
                // Written while the run was going. A file written after it
                // ended is not its output, however soon after.
                if written < self.started || written > self.ended {
                    continue;
                }
                let Ok(relative) = path.strip_prefix(root) else {
                    continue;
                };
                let relative: Vec<String> = relative
                    .components()
                    .map(|part| part.as_os_str().to_string_lossy().to_string())
                    .collect();
                let written: chrono::DateTime<chrono::Utc> = written.into();
                self.files.push(Output {
                    path: relative.join("/"),
                    size_bytes: meta.len(),
                    written_at: written.to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
                    checkpoint: looks_like_checkpoint(&name),
                    here: None,
                });
            }
        }
    }
}

/// The files under `cwd` that were written between `started` and `ended`.
pub fn collect(cwd: &Path, started: SystemTime, ended: SystemTime) -> Outputs {
    let mut walk = Walk {
        started,
        ended,
        deadline: Instant::now() + BUDGET,
        visited: 0,
        stopped: false,
        truncated: false,
        files: Vec::new(),
    };
    walk.folder(cwd, cwd, 0);
    // When the list has to be cut, the checkpoints are what is kept.
    listed(walk.files, walk.truncated, None)
}

pub fn write(dir: &Path, outputs: &Outputs) -> std::io::Result<()> {
    let text = serde_json::to_string(outputs).map_err(std::io::Error::other)?;
    std::fs::write(dir.join(FILE_NAME), text)
}

/// The files the run whose folder is `dir` wrote. A run that is still
/// going, or is from before this was noted, has no list.
pub fn read(dir: &Path) -> Option<Outputs> {
    let text = std::fs::read_to_string(dir.join(FILE_NAME)).ok()?;
    let outputs: Outputs = serde_json::from_str(&text).ok()?;
    (outputs.schema == 1).then_some(outputs)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(text: &str) -> SystemTime {
        chrono::DateTime::parse_from_rfc3339(text).unwrap().into()
    }

    fn file(path: &Path, bytes: usize, written: &str) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, vec![7u8; bytes]).unwrap();
        std::fs::File::options()
            .write(true)
            .open(path)
            .unwrap()
            .set_modified(at(written))
            .unwrap();
    }

    #[test]
    fn weights_are_told_by_the_ending_of_their_name() {
        for name in [
            "model.pt",
            "epoch-3.ckpt",
            "MODEL.SAFETENSORS",
            "weights.gguf",
            "a.b.onnx",
        ] {
            assert!(looks_like_checkpoint(name), "{name}");
        }
        for name in ["train.py", "log.txt", "pt", ".pt", "model.pt.bak", "notes"] {
            assert!(!looks_like_checkpoint(name), "{name}");
        }
    }

    #[test]
    fn only_what_was_written_during_the_run_is_listed() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let (start, end) = ("2026-11-12T10:00:00Z", "2026-11-12T10:01:00Z");
        file(&root.join("train.py"), 100, "2026-11-12T09:00:00Z");
        file(&root.join("models/small.pt"), 10, "2026-11-12T10:00:30Z");
        file(&root.join("models/large.pt"), 5000, "2026-11-12T10:00:59Z");
        file(&root.join("log.csv"), 90_000, "2026-11-12T10:00:10Z");
        file(&root.join("old.pt"), 10, "2026-11-12T09:59:59Z");
        file(&root.join("after.pt"), 10, "2026-11-12T10:01:01Z");
        // Places that hold no output of a run.
        file(&root.join(".git/index"), 10, "2026-11-12T10:00:30Z");
        file(
            &root.join("__pycache__/train.cpython-313.pyc"),
            10,
            "2026-11-12T10:00:30Z",
        );
        file(&root.join("env/pyvenv.cfg"), 10, "2026-11-12T09:00:00Z");
        file(&root.join("env/lib/torch.bin"), 10, "2026-11-12T10:00:30Z");

        let found = collect(root, at(start), at(end));
        assert!(!found.truncated);
        let paths: Vec<&str> = found.files.iter().map(|f| f.path.as_str()).collect();
        // Checkpoints first, the largest first, then the rest.
        assert_eq!(paths, ["models/large.pt", "models/small.pt", "log.csv"]);
        assert_eq!(found.files[0].size_bytes, 5000);
        assert_eq!(found.files[0].written_at, "2026-11-12T10:00:59Z");
        assert!(found.files[0].checkpoint);
        assert!(!found.files[2].checkpoint);
    }

    #[test]
    fn a_long_list_is_cut_and_says_so() {
        let tmp = tempfile::tempdir().unwrap();
        for i in 0..(MAX_FILES + 5) {
            file(
                &tmp.path().join(format!("out/part-{i:04}.csv")),
                1,
                "2026-11-12T10:00:30Z",
            );
        }
        file(&tmp.path().join("out/model.pt"), 1, "2026-11-12T10:00:30Z");
        let found = collect(
            tmp.path(),
            at("2026-11-12T10:00:00Z"),
            at("2026-11-12T10:01:00Z"),
        );
        assert!(found.truncated);
        assert_eq!(found.files.len(), MAX_FILES);
        assert_eq!(
            found.files[0].path, "out/model.pt",
            "the checkpoint is kept"
        );
    }

    #[test]
    fn a_folder_that_is_too_deep_is_not_walked_to_the_bottom() {
        let tmp = tempfile::tempdir().unwrap();
        let mut deep = tmp.path().to_path_buf();
        for level in 0..(MAX_DEPTH + 2) {
            deep = deep.join(format!("d{level}"));
        }
        file(&deep.join("model.pt"), 1, "2026-11-12T10:00:30Z");
        file(&tmp.path().join("d0/near.pt"), 1, "2026-11-12T10:00:30Z");
        let found = collect(
            tmp.path(),
            at("2026-11-12T10:00:00Z"),
            at("2026-11-12T10:01:00Z"),
        );
        assert!(found.truncated);
        assert_eq!(found.files.len(), 1);
        assert_eq!(found.files[0].path, "d0/near.pt");
    }

    #[test]
    fn the_list_is_kept_and_read_back() {
        let tmp = tempfile::tempdir().unwrap();
        assert!(read(tmp.path()).is_none());
        let outputs = Outputs {
            schema: 1,
            truncated: false,
            files: vec![Output {
                path: "models/starter.pt".into(),
                size_bytes: 5632,
                written_at: "2026-11-12T05:21:26Z".into(),
                checkpoint: true,
                here: None,
            }],
            machine: None,
        };
        write(tmp.path(), &outputs).unwrap();
        assert_eq!(read(tmp.path()), Some(outputs));
        std::fs::write(
            tmp.path().join(FILE_NAME),
            r#"{"schema":9,"truncated":false,"files":[]}"#,
        )
        .unwrap();
        assert!(read(tmp.path()).is_none());
    }
}
