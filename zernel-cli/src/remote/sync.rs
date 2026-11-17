// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! Files between this computer and a machine.
//!
//! The folder a run is started in is copied to the machine, into
//! `~/zernel-runs/<folder>-<8 letters>` there, the letters being worked
//! out from where the folder is here, so that the next run from the same
//! folder lands in the same place. With rsync on both sides only what
//! changed is sent; without it the whole folder goes as a tar stream.
//! Nothing there is removed: files a run wrote stay where they are.
//!
//! Left out: version control, virtual environments, caches, and whatever
//! a `.zernelignore` in the folder names (one pattern a line, as rsync
//! and tar read them).

use super::ssh::{quote, Connection};
use anyhow::{bail, Context, Result};
use std::path::{Component, Path, PathBuf};
use std::process::Stdio;

/// Never sent.
pub const LEFT_OUT: [&str; 12] = [
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "__pycache__",
    ".ipynb_checkpoints",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "node_modules",
    ".zernel-remote",
];

/// The file of the user's own patterns.
pub const IGNORE_FILE: &str = ".zernelignore";

/// FNV-1a: the same letters for the same folder on every run, whatever
/// version of Rust zernel was built with.
fn fingerprint(text: &str) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in text.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

/// The folder on the machine, from its home folder, that the folder `cwd`
/// is copied to. Only plain letters reach the machine.
pub fn remote_folder(cwd: &Path) -> String {
    let name: String = cwd
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_default()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
                c
            } else {
                '-'
            }
        })
        .take(40)
        .collect();
    let name = name.trim_start_matches(['.', '-']);
    let name = if name.is_empty() { "project" } else { name };
    format!(
        "zernel-runs/{name}-{:08x}",
        fingerprint(&cwd.to_string_lossy()) as u32
    )
}

/// What was sent.
#[derive(Debug, Default)]
pub struct Sent {
    pub how: &'static str,
    pub files: Option<u64>,
    pub bytes: Option<u64>,
}

fn ignore_file(cwd: &Path) -> Option<PathBuf> {
    let path = cwd.join(IGNORE_FILE);
    path.is_file().then_some(path)
}

/// True when this computer has rsync.
pub fn rsync_here() -> bool {
    std::process::Command::new("rsync")
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

/// Reads the counts out of what `rsync --stats` printed.
pub fn parse_rsync_stats(text: &str) -> (Option<u64>, Option<u64>) {
    let number = |label: &str| {
        text.lines()
            .find_map(|line| line.trim().strip_prefix(label))
            .and_then(|rest| {
                rest.split_whitespace()
                    .next()
                    .map(|n| n.replace(',', ""))
                    .and_then(|n| n.parse::<u64>().ok())
            })
    };
    (
        number("Number of regular files transferred:"),
        number("Total transferred file size:"),
    )
}

/// Copies the folder `cwd` to `folder` on the machine.
pub async fn send(
    connection: &Connection,
    cwd: &Path,
    folder: &str,
    rsync_there: bool,
) -> Result<Sent> {
    let made = connection
        .run(
            &format!("mkdir -p {}", quote(folder)),
            super::ssh::COMMAND_TIME,
        )
        .await?;
    if !made.ok() {
        bail!(
            "the folder {folder} could not be made on the machine: {}",
            made.stderr.trim()
        );
    }
    if rsync_there && rsync_here() {
        let mut command = tokio::process::Command::new("rsync");
        command.args(["-a", "--partial", "--stats", "-e"]);
        command.arg(connection.rsync_shell());
        for left_out in LEFT_OUT {
            command.arg(format!("--exclude=/{left_out}"));
            command.arg(format!("--exclude={left_out}/"));
        }
        if let Some(ignore) = ignore_file(cwd) {
            command.arg(format!("--exclude-from={}", ignore.display()));
        }
        command
            .arg("./")
            .arg(format!("{}:{folder}/", connection.name))
            .current_dir(cwd)
            .stdin(Stdio::null());
        let output = command
            .output()
            .await
            .context("rsync could not be started")?;
        if !output.status.success() {
            bail!(
                "rsync could not copy the folder: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            );
        }
        let (files, bytes) = parse_rsync_stats(&String::from_utf8_lossy(&output.stdout));
        return Ok(Sent {
            how: "rsync",
            files,
            bytes,
        });
    }

    // Without rsync: the whole folder as a tar stream into tar there. The
    // command line holds only the folder's plain name.
    let mut pack = std::process::Command::new("tar");
    pack.args(["-c", "-f", "-"]);
    // GNU tar matches a pattern without a slash against every part of a
    // name, as the rsync patterns above do for folders.
    for left_out in LEFT_OUT {
        pack.arg(format!("--exclude={left_out}"));
    }
    if let Some(ignore) = ignore_file(cwd) {
        pack.arg(format!("--exclude-from={}", ignore.display()));
    }
    pack.args(["-C"]).arg(cwd).arg(".");
    pack.stdout(Stdio::piped()).stdin(Stdio::null());
    let mut packer = pack.spawn().context("tar could not be started")?;
    let packed = packer.stdout.take().context("no output from tar")?;
    let unpack = std::process::Command::new("ssh")
        .args(connection.ssh_words())
        .arg(format!("tar -x -f - -C {}", quote(folder)))
        .stdin(Stdio::from(packed))
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output();
    let unpacked = tokio::task::spawn_blocking(move || unpack)
        .await
        .context("the copy did not finish")?
        .context("ssh could not be started")?;
    let packed_ok = packer.wait().map(|s| s.success()).unwrap_or(false);
    if !unpacked.status.success() || !packed_ok {
        bail!(
            "the folder could not be copied: {}",
            String::from_utf8_lossy(&unpacked.stderr).trim()
        );
    }
    Ok(Sent {
        how: "tar",
        files: None,
        bytes: None,
    })
}

/// A path a run's file list gives, checked to stay inside the folder: no
/// absolute path, no `..`.
pub fn inside(path: &str) -> Result<PathBuf> {
    let relative = Path::new(path);
    if path.is_empty()
        || relative.is_absolute()
        || path.contains('\n')
        || !relative
            .components()
            .all(|part| matches!(part, Component::Normal(_)))
    {
        bail!("not a path inside the run's folder: {path:?}");
    }
    Ok(relative.to_path_buf())
}

/// Fetches `path`, from the folder `folder` on the machine, to the same
/// place under `cwd` here. Returns where it went.
pub async fn fetch(
    connection: &Connection,
    folder: &str,
    path: &str,
    cwd: &Path,
    rsync_there: bool,
) -> Result<PathBuf> {
    let relative = inside(path)?;
    let target = cwd.join(&relative);
    if let Some(parent) = target.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("cannot make {}", parent.display()))?;
    }
    if rsync_there && rsync_here() {
        let mut command = tokio::process::Command::new("rsync");
        // -s: the path reaches rsync on the machine as it is, not through
        // a shell.
        command
            .args(["-a", "-s", "--partial", "-e"])
            .arg(connection.rsync_shell())
            .arg(format!("{}:{folder}/{path}", connection.name))
            .arg(&target)
            .stdin(Stdio::null());
        if std::io::IsTerminal::is_terminal(&std::io::stdout()) {
            command.arg("--info=progress2");
        } else {
            command.stdout(Stdio::null());
        }
        let status = command
            .status()
            .await
            .context("rsync could not be started")?;
        if !status.success() {
            bail!("rsync could not fetch {path}");
        }
        return Ok(target);
    }
    let partial = target.with_extension("zernel-partial");
    let file = std::fs::File::create(&partial)
        .with_context(|| format!("cannot write {}", partial.display()))?;
    let mut child = connection
        .start(&format!(
            "cd {} && exec cat -- {}",
            quote(folder),
            quote(path)
        ))
        .await?;
    let mut stdout = child.stdout.take().context("no output from the machine")?;
    let mut out = tokio::fs::File::from_std(file);
    tokio::io::copy(&mut stdout, &mut out).await?;
    let status = child.wait().await?;
    if !status.success() {
        let _ = std::fs::remove_file(&partial);
        bail!("{path} could not be read on the machine");
    }
    std::fs::rename(&partial, &target)?;
    Ok(target)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_folder_lands_in_the_same_place_every_time() {
        let a = remote_folder(Path::new("/home/ada/zernel-projects/digits"));
        assert_eq!(
            a,
            remote_folder(Path::new("/home/ada/zernel-projects/digits"))
        );
        assert!(a.starts_with("zernel-runs/digits-"));
        assert_eq!(a.len(), "zernel-runs/digits-".len() + 8);
        let b = remote_folder(Path::new("/home/ada/other/digits"));
        assert_ne!(a, b);
        assert!(remote_folder(Path::new("/home/ada/my project; rm -rf ~"))
            .starts_with("zernel-runs/my-project--rm--rf---"));
        assert!(remote_folder(Path::new("/")).starts_with("zernel-runs/project-"));
        assert!(remote_folder(Path::new("/x/..hidden")).starts_with("zernel-runs/hidden-"));
    }

    #[test]
    fn only_paths_inside_the_folder_are_fetched() {
        assert!(inside("models/model.pt").is_ok());
        assert!(inside("a b/c.ckpt").is_ok());
        assert!(inside("../secret").is_err());
        assert!(inside("models/../../x").is_err());
        assert!(inside("/etc/passwd").is_err());
        assert!(inside("./x").is_err());
        assert!(inside("").is_err());
    }

    #[test]
    fn rsync_counts_are_read() {
        let text = "Number of files: 12 (reg: 9, dir: 3)\nNumber of regular files transferred: 4\n\
Total file size: 1,234,567 bytes\nTotal transferred file size: 12,345 bytes\n";
        assert_eq!(parse_rsync_stats(text), (Some(4), Some(12345)));
        assert_eq!(parse_rsync_stats(""), (None, None));
    }
}
