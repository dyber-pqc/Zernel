// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! The machine being scanned: its files and the programs asked about it.
//!
//! Scans and fixes go through this, never to the file system or to a
//! program directly, so the tests can give them a machine made of a
//! temporary folder and canned program output.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// What a program printed and whether it succeeded.
#[derive(Clone, Debug)]
pub struct Output {
    pub ok: bool,
    pub stdout: String,
    pub stderr: String,
}

pub trait Host: Send + Sync {
    /// The folder that stands for `/`.
    fn root(&self) -> &Path;

    /// Run a program of this machine. None if it could not be started.
    fn run(&self, program: &str, args: &[&str]) -> Option<Output>;

    /// Where the absolute path `path` of the machine really is.
    fn at(&self, path: &str) -> PathBuf {
        self.root().join(path.trim_start_matches('/'))
    }

    /// The machine's path of a file found under `root`.
    fn shown(&self, real: &Path) -> String {
        let inner = real.strip_prefix(self.root()).unwrap_or(real);
        format!("/{}", inner.to_string_lossy().trim_start_matches('/'))
    }

    /// The text of a file that belongs to the system.
    fn read(&self, path: &str) -> Option<String> {
        let bytes = read_bounded(&self.at(path), true)?;
        String::from_utf8(bytes).ok()
    }

    /// The text of a file in a place a user controls, such as a home
    /// folder. The daemon reads as root, so it does not follow a link
    /// that a user put there to point it at somebody else's file.
    fn read_owned(&self, path: &str) -> Option<String> {
        let bytes = read_bounded(&self.at(path), false)?;
        String::from_utf8(bytes).ok()
    }

    fn exists(&self, path: &str) -> bool {
        self.at(path).exists()
    }

    /// Whether `path` is a folder itself, not a link to one.
    fn is_own_dir(&self, path: &str) -> bool {
        std::fs::symlink_metadata(self.at(path)).is_ok_and(|meta| meta.is_dir())
    }
}

/// The most that is read of any one file. Nothing the scan looks at comes
/// near it.
pub const MAX_READ: u64 = 2 * 1024 * 1024;

/// Read a regular file of at most `MAX_READ` bytes. Never waits on a pipe
/// or reads a device that somebody put where a file should be. With
/// `follow` false, a link in the last place of the path is refused.
pub fn read_bounded(path: &Path, follow: bool) -> Option<Vec<u8>> {
    use std::io::Read;
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let mut flags = libc::O_NONBLOCK;
        if !follow {
            flags |= libc::O_NOFOLLOW;
        }
        options.custom_flags(flags);
    }
    #[cfg(not(unix))]
    if !follow
        && std::fs::symlink_metadata(path)
            .ok()?
            .file_type()
            .is_symlink()
    {
        return None;
    }
    let file = options.open(path).ok()?;
    let meta = file.metadata().ok()?;
    if !meta.is_file() || meta.len() > MAX_READ {
        return None;
    }
    let mut bytes = Vec::new();
    file.take(MAX_READ).read_to_end(&mut bytes).ok()?;
    Some(bytes)
}

/// This machine.
pub struct RealHost {
    root: PathBuf,
}

impl RealHost {
    pub fn new() -> RealHost {
        RealHost {
            root: PathBuf::from("/"),
        }
    }
}

impl Default for RealHost {
    fn default() -> Self {
        RealHost::new()
    }
}

impl Host for RealHost {
    fn root(&self) -> &Path {
        &self.root
    }

    fn run(&self, program: &str, args: &[&str]) -> Option<Output> {
        // A fixed search path: the daemon runs as root and must not pick
        // up a program from somewhere a user can write to.
        let output = std::process::Command::new(program)
            .args(args)
            .env_clear()
            .env("PATH", "/usr/sbin:/usr/bin:/sbin:/bin")
            .env("LC_ALL", "C")
            .stdin(std::process::Stdio::null())
            .output()
            .ok()?;
        Some(Output {
            ok: output.status.success(),
            stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        })
    }
}

type Handler = Box<dyn Fn(&FakeHost, &[&str]) -> Output + Send + Sync>;

/// A machine for tests: a folder, and programs that answer from a table
/// or from a function that can look at the folder.
pub struct FakeHost {
    root: PathBuf,
    programs: Mutex<HashMap<String, Handler>>,
    /// Every command that was run, in order.
    pub log: Mutex<Vec<String>>,
}

impl FakeHost {
    pub fn new(root: impl Into<PathBuf>) -> FakeHost {
        FakeHost {
            root: root.into(),
            programs: Mutex::new(HashMap::new()),
            log: Mutex::new(Vec::new()),
        }
    }

    /// `program` with exactly `args` prints `stdout` and succeeds.
    pub fn answers(&self, program: &str, args: &[&str], stdout: &str) {
        let key = format!("{program} {}", args.join(" "));
        let text = stdout.to_string();
        self.programs.lock().unwrap().insert(
            key,
            Box::new(move |_, _| Output {
                ok: true,
                stdout: text.clone(),
                stderr: String::new(),
            }),
        );
    }

    /// `program` with exactly `args` fails and prints `stderr`.
    pub fn fails(&self, program: &str, args: &[&str], stderr: &str) {
        let key = format!("{program} {}", args.join(" "));
        let text = stderr.to_string();
        self.programs
            .lock()
            .unwrap()
            .insert(key, Box::new(move |_, _| failed(&text)));
    }

    /// `program`, whatever its arguments, is answered by `handler`. An
    /// answer set for exact arguments comes first.
    pub fn program(
        &self,
        program: &str,
        handler: impl Fn(&FakeHost, &[&str]) -> Output + Send + Sync + 'static,
    ) {
        self.programs
            .lock()
            .unwrap()
            .insert(program.to_string(), Box::new(handler));
    }

    pub fn write(&self, path: &str, content: &str) {
        let real = self.at(path);
        std::fs::create_dir_all(real.parent().unwrap()).unwrap();
        std::fs::write(real, content).unwrap();
    }

    pub fn ran(&self, command: &str) -> bool {
        self.log.lock().unwrap().iter().any(|line| line == command)
    }
}

impl Host for FakeHost {
    fn root(&self) -> &Path {
        &self.root
    }

    fn run(&self, program: &str, args: &[&str]) -> Option<Output> {
        let exact = format!("{program} {}", args.join(" "));
        self.log.lock().unwrap().push(exact.trim_end().to_string());
        let programs = self.programs.lock().unwrap();
        let handler = programs.get(&exact).or_else(|| programs.get(program))?;
        Some(handler(self, args))
    }
}

pub fn ok(stdout: &str) -> Output {
    Output {
        ok: true,
        stdout: stdout.to_string(),
        stderr: String::new(),
    }
}

pub fn failed(stderr: &str) -> Output {
    Output {
        ok: false,
        stdout: String::new(),
        stderr: stderr.to_string(),
    }
}

/// Accounts with a home folder of their own, as (name, home): root and
/// ordinary users.
pub fn accounts(host: &dyn Host) -> Vec<(String, String)> {
    let Some(passwd) = host.read("/etc/passwd") else {
        return Vec::new();
    };
    passwd
        .lines()
        .filter_map(|line| {
            let fields: Vec<&str> = line.split(':').collect();
            let uid: u32 = fields.get(2)?.parse().ok()?;
            let home = fields.get(5)?;
            let ordinary = uid == 0 || (1000..60000).contains(&uid);
            (ordinary && home.starts_with('/') && *home != "/")
                .then(|| (fields[0].to_string(), home.to_string()))
        })
        .collect()
}

/// Write a file so that a reader sees the old content or the new, never
/// half of it. The folder must exist.
pub fn write_file(host: &dyn Host, path: &str, content: &str) -> std::io::Result<()> {
    let real = host.at(path);
    let mut temporary = real.clone().into_os_string();
    temporary.push(".zernel-new");
    let temporary = PathBuf::from(temporary);
    std::fs::write(&temporary, content)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&temporary, std::fs::Permissions::from_mode(0o644))?;
    }
    std::fs::rename(&temporary, &real).inspect_err(|_| {
        let _ = std::fs::remove_file(&temporary);
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn files_are_read_whole_or_not_at_all() {
        let dir = tempfile::tempdir().unwrap();
        let host = FakeHost::new(dir.path());
        host.write("/etc/small", "text");
        assert_eq!(host.read("/etc/small").as_deref(), Some("text"));
        assert_eq!(host.read_owned("/etc/small").as_deref(), Some("text"));
        assert!(host.read("/etc/missing").is_none());
        assert!(host.read("/etc").is_none());

        let big = std::fs::File::create(host.at("/etc/big")).unwrap();
        big.set_len(MAX_READ + 1).unwrap();
        assert!(host.read("/etc/big").is_none());
        std::fs::write(host.at("/etc/binary"), [0xff, 0xfe, 0x00]).unwrap();
        assert!(host.read("/etc/binary").is_none());
    }

    #[cfg(unix)]
    #[test]
    fn links_are_followed_for_the_system_and_refused_for_users() {
        let dir = tempfile::tempdir().unwrap();
        let host = FakeHost::new(dir.path());
        host.write("/etc/nginx/sites-available/api", "server {}");
        std::fs::create_dir_all(host.at("/etc/nginx/sites-enabled")).unwrap();
        std::os::unix::fs::symlink(
            host.at("/etc/nginx/sites-available/api"),
            host.at("/etc/nginx/sites-enabled/api"),
        )
        .unwrap();
        assert_eq!(
            host.read("/etc/nginx/sites-enabled/api").as_deref(),
            Some("server {}")
        );
        assert!(host.read_owned("/etc/nginx/sites-enabled/api").is_none());
        assert!(host.is_own_dir("/etc/nginx/sites-available"));
        std::os::unix::fs::symlink(host.at("/etc/nginx"), host.at("/etc/link")).unwrap();
        assert!(!host.is_own_dir("/etc/link") && host.exists("/etc/link"));
    }

    /// A pipe where a file should be must not hang the scan.
    #[cfg(unix)]
    #[test]
    fn a_pipe_is_not_waited_on() {
        let dir = tempfile::tempdir().unwrap();
        let host = FakeHost::new(dir.path());
        std::fs::create_dir_all(host.at("/home/mal/.ssh")).unwrap();
        let path =
            std::ffi::CString::new(host.at("/home/mal/.ssh/id.pub").to_str().unwrap()).unwrap();
        // SAFETY: a valid C string, and the call only creates a pipe.
        assert_eq!(unsafe { libc::mkfifo(path.as_ptr(), 0o644) }, 0);
        assert!(host.read_owned("/home/mal/.ssh/id.pub").is_none());
        assert!(host.read("/home/mal/.ssh/id.pub").is_none());
    }

    #[test]
    fn only_root_and_ordinary_users_have_accounts_to_look_at() {
        let dir = tempfile::tempdir().unwrap();
        let host = FakeHost::new(dir.path());
        host.write(
            "/etc/passwd",
            "root:x:0:0:root:/root:/bin/bash\ndaemon:x:1:1::/usr/sbin:/usr/sbin/nologin\nada:x:1000:1000::/home/ada:/bin/bash\nnobody:x:65534:65534::/nonexistent:/usr/sbin/nologin\nodd:x:1001:1001::/:/bin/sh\nbroken line\n",
        );
        assert_eq!(
            accounts(&host),
            [
                ("root".to_string(), "/root".to_string()),
                ("ada".to_string(), "/home/ada".to_string())
            ]
        );
    }
}
