// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! How fast a dataset can be read from where it is stored.
//!
//! Every file under a path is read once, from start to end, and the time
//! is taken. Nothing is decoded: this is the speed of the storage and the
//! file system, which is the most any loader can get out of them.
//!
//! A file that was read a moment ago is served from memory, so a second
//! run is faster than the first. The first run after the machine starts
//! is the one that shows the disk.

use anyhow::{bail, Context, Result};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

/// What one pass over the files gave.
#[derive(Debug, Clone, PartialEq)]
pub struct ReadSpeed {
    /// Files read to their end.
    pub files: u64,
    /// Files that could not be opened or read.
    pub unreadable: u64,
    pub bytes: u64,
    pub seconds: f64,
    pub threads: usize,
}

impl ReadSpeed {
    pub fn megabytes_per_second(&self) -> Option<f64> {
        (self.seconds > 0.0).then_some(self.bytes as f64 / 1e6 / self.seconds)
    }

    pub fn files_per_second(&self) -> Option<f64> {
        (self.seconds > 0.0).then_some(self.files as f64 / self.seconds)
    }
}

/// Every file under `path`, or `path` itself when it is a file. Links to
/// folders are not followed, so a link back up the tree cannot make this
/// run for ever.
pub fn files_under(path: &Path) -> Result<Vec<PathBuf>> {
    if !path.exists() {
        bail!("path not found: {}", path.display());
    }
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    let mut found = Vec::new();
    let mut folders = vec![path.to_path_buf()];
    while let Some(folder) = folders.pop() {
        let entries = std::fs::read_dir(&folder)
            .with_context(|| format!("cannot list {}", folder.display()))?;
        for entry in entries.flatten() {
            let Ok(kind) = entry.file_type() else {
                continue;
            };
            if kind.is_dir() {
                folders.push(entry.path());
            } else if kind.is_file() || entry.path().is_file() {
                found.push(entry.path());
            }
        }
    }
    found.sort();
    Ok(found)
}

/// Reads every file under `path` once, with `threads` readers at a time.
pub fn measure(path: &Path, threads: usize) -> Result<ReadSpeed> {
    if threads == 0 {
        bail!("--threads must be at least 1");
    }
    let files = files_under(path)?;
    if files.is_empty() {
        bail!("there are no files under {}", path.display());
    }

    let next = AtomicUsize::new(0);
    let read_files = AtomicU64::new(0);
    let unreadable = AtomicU64::new(0);
    let bytes = AtomicU64::new(0);

    let start = Instant::now();
    std::thread::scope(|scope| {
        for _ in 0..threads.min(files.len()) {
            scope.spawn(|| {
                let mut buffer = vec![0u8; 1 << 20];
                loop {
                    let Some(path) = files.get(next.fetch_add(1, Ordering::Relaxed)) else {
                        return;
                    };
                    match read_whole(path, &mut buffer) {
                        Ok(n) => {
                            read_files.fetch_add(1, Ordering::Relaxed);
                            bytes.fetch_add(n, Ordering::Relaxed);
                        }
                        Err(_) => {
                            unreadable.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            });
        }
    });
    let seconds = start.elapsed().as_secs_f64();

    Ok(ReadSpeed {
        files: read_files.into_inner(),
        unreadable: unreadable.into_inner(),
        bytes: bytes.into_inner(),
        seconds,
        threads: threads.min(files.len()),
    })
}

fn read_whole(path: &Path, buffer: &mut [u8]) -> std::io::Result<u64> {
    let mut file = File::open(path)?;
    let mut total = 0u64;
    loop {
        let n = file.read(buffer)?;
        if n == 0 {
            return Ok(total);
        }
        total += n as u64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_file_under_a_folder_is_read_once() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("a").join("b")).unwrap();
        std::fs::write(dir.path().join("one.bin"), vec![1u8; 1000]).unwrap();
        std::fs::write(dir.path().join("a").join("two.bin"), vec![2u8; 2_500_000]).unwrap();
        std::fs::write(dir.path().join("a").join("b").join("three.bin"), b"").unwrap();

        for threads in [1, 2, 8] {
            let speed = measure(dir.path(), threads).unwrap();
            assert_eq!(speed.files, 3);
            assert_eq!(speed.unreadable, 0);
            assert_eq!(speed.bytes, 2_501_000);
            assert_eq!(speed.threads, threads.min(3));
            assert!(speed.seconds >= 0.0);
        }
    }

    #[test]
    fn one_file_is_a_dataset_too() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.csv");
        std::fs::write(&path, "a,b\n1,2\n").unwrap();
        let speed = measure(&path, 4).unwrap();
        assert_eq!((speed.files, speed.bytes, speed.threads), (1, 8, 1));
    }

    #[test]
    fn nothing_to_read_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let empty = measure(dir.path(), 1).unwrap_err().to_string();
        assert!(empty.contains("there are no files under"), "{empty}");
        let missing = measure(&dir.path().join("nowhere"), 1)
            .unwrap_err()
            .to_string();
        assert!(missing.contains("path not found"), "{missing}");
        std::fs::write(dir.path().join("f"), b"x").unwrap();
        assert!(measure(dir.path(), 0).is_err());
    }

    #[test]
    fn rates_need_a_time() {
        let speed = ReadSpeed {
            files: 10,
            unreadable: 0,
            bytes: 5_000_000,
            seconds: 2.0,
            threads: 1,
        };
        assert_eq!(speed.megabytes_per_second(), Some(2.5));
        assert_eq!(speed.files_per_second(), Some(5.0));
        let instant = ReadSpeed {
            seconds: 0.0,
            ..speed
        };
        assert_eq!(instant.megabytes_per_second(), None);
        assert_eq!(instant.files_per_second(), None);
    }
}
