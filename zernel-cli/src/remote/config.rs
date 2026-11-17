// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! The machines of ~/.ssh/config.
//!
//! A machine is a `Host` entry of the user's SSH settings, with one name
//! and no pattern: `Host gpu-box` is one, `Host *.lab` is not. Files named
//! by `Include` are read too. `zernel machine add` writes a new entry at
//! the end of the file, and changes nothing else in it.

use super::ssh::valid_name;
use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};

/// How deep `Include` is followed.
const MAX_INCLUDE_DEPTH: usize = 5;

pub fn ssh_folder() -> PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".ssh")
}

pub fn config_path() -> PathBuf {
    ssh_folder().join("config")
}

/// A line of the settings as keyword and arguments. ssh takes "Key value"
/// and "Key=value", and arguments in double quotes.
fn split_line(line: &str) -> Option<(String, Vec<String>)> {
    let line = line.trim();
    if line.is_empty() || line.starts_with('#') {
        return None;
    }
    let end = line
        .find(|c: char| c.is_whitespace() || c == '=')
        .unwrap_or(line.len());
    let keyword = line[..end].to_ascii_lowercase();
    let rest = line[end..].trim_start_matches(|c: char| c.is_whitespace() || c == '=');
    let mut words = Vec::new();
    let mut word = String::new();
    let mut quoted = false;
    let mut any = false;
    for c in rest.chars() {
        match c {
            '"' => {
                quoted = !quoted;
                any = true;
            }
            c if c.is_whitespace() && !quoted => {
                if any {
                    words.push(std::mem::take(&mut word));
                    any = false;
                }
            }
            c => {
                word.push(c);
                any = true;
            }
        }
    }
    if any {
        words.push(word);
    }
    Some((keyword, words))
}

/// True for a Host word that names one machine: not a pattern, not a
/// negation.
fn single(word: &str) -> bool {
    !word.contains(['*', '?', '!', ',']) && valid_name(word)
}

/// Matches a file name against a pattern with `*` and `?`.
fn matches(pattern: &str, name: &str) -> bool {
    let (p, n): (Vec<char>, Vec<char>) = (pattern.chars().collect(), name.chars().collect());
    let (mut i, mut j, mut star, mut mark) = (0, 0, None, 0);
    while j < n.len() {
        if i < p.len() && (p[i] == '?' || p[i] == n[j]) {
            i += 1;
            j += 1;
        } else if i < p.len() && p[i] == '*' {
            star = Some(i);
            mark = j;
            i += 1;
        } else if let Some(s) = star {
            i = s + 1;
            mark += 1;
            j = mark;
        } else {
            return false;
        }
    }
    while i < p.len() && p[i] == '*' {
        i += 1;
    }
    i == p.len()
}

/// The files an Include names: relative ones are in ~/.ssh, `~` is the
/// home folder, and the last part may hold `*` and `?`.
fn included(word: &str) -> Vec<PathBuf> {
    let path = if let Some(rest) = word.strip_prefix("~/") {
        dirs::home_dir().unwrap_or_default().join(rest)
    } else if Path::new(word).is_absolute() {
        PathBuf::from(word)
    } else {
        ssh_folder().join(word)
    };
    let Some(name) = path.file_name().map(|n| n.to_string_lossy().to_string()) else {
        return Vec::new();
    };
    if !name.contains(['*', '?']) {
        return vec![path];
    }
    let Some(parent) = path.parent() else {
        return Vec::new();
    };
    let mut found: Vec<PathBuf> = std::fs::read_dir(parent)
        .map(|entries| {
            entries
                .flatten()
                .filter(|entry| matches(&name, &entry.file_name().to_string_lossy()))
                .map(|entry| entry.path())
                .collect()
        })
        .unwrap_or_default();
    found.sort();
    found
}

fn read_hosts(path: &Path, depth: usize, names: &mut Vec<String>) {
    let Ok(text) = std::fs::read_to_string(path) else {
        return;
    };
    hosts_in(&text, depth, names);
}

/// The single-name hosts of the text of a settings file, in order.
fn hosts_in(text: &str, depth: usize, names: &mut Vec<String>) {
    for line in text.lines() {
        let Some((keyword, words)) = split_line(line) else {
            continue;
        };
        match keyword.as_str() {
            "host" => {
                for word in words.iter().filter(|word| single(word)) {
                    if !names.contains(word) {
                        names.push(word.clone());
                    }
                }
            }
            "include" if depth < MAX_INCLUDE_DEPTH => {
                for word in &words {
                    for path in included(word) {
                        read_hosts(&path, depth + 1, names);
                    }
                }
            }
            _ => {}
        }
    }
}

/// The machines of ~/.ssh/config, in the order they are written there.
pub fn machines() -> Vec<String> {
    let mut names = Vec::new();
    read_hosts(&config_path(), 0, &mut names);
    names
}

/// A new machine for ~/.ssh/config.
#[derive(Debug, Clone, Default)]
pub struct Entry {
    pub name: String,
    pub host: String,
    pub user: Option<String>,
    pub port: Option<u16>,
    pub identity: Option<String>,
    pub jump: Option<String>,
}

fn plain_host(host: &str) -> bool {
    !host.is_empty()
        && host.len() <= 253
        && !host.starts_with('-')
        && host
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_' | ':' | '[' | ']'))
}

fn plain_user(user: &str) -> bool {
    !user.is_empty()
        && user.len() <= 64
        && !user.starts_with('-')
        && user
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
}

impl Entry {
    /// Refuses what ssh would read otherwise than meant.
    pub fn check(&self) -> Result<()> {
        if !valid_name(&self.name) {
            bail!(
                "a machine name is letters, digits, dots, dashes and underscores, not starting with a dash or a dot: {:?}",
                self.name
            );
        }
        if !plain_host(&self.host) {
            bail!("not a host name or address: {:?}", self.host);
        }
        if let Some(user) = &self.user {
            if !plain_user(user) {
                bail!("not a user name: {user:?}");
            }
        }
        if self.port == Some(0) {
            bail!("0 is not a port");
        }
        if let Some(identity) = &self.identity {
            if identity.is_empty() || identity.contains(['"', '\n', '\r']) {
                bail!("not a key file: {identity:?}");
            }
        }
        if let Some(jump) = &self.jump {
            if !jump.split(',').all(|hop| {
                let (user, rest) = hop.split_once('@').unwrap_or(("", hop));
                (user.is_empty() || plain_user(user)) && plain_host(rest)
            }) {
                bail!("not a jump host: {jump:?}");
            }
        }
        Ok(())
    }

    /// The entry as it is written to the file.
    pub fn text(&self) -> String {
        let mut text = format!(
            "\n# Added by Zernel ML Studio\nHost {}\n    HostName {}\n",
            self.name, self.host
        );
        if let Some(user) = &self.user {
            text.push_str(&format!("    User {user}\n"));
        }
        if let Some(port) = self.port {
            text.push_str(&format!("    Port {port}\n"));
        }
        if let Some(identity) = &self.identity {
            text.push_str(&format!("    IdentityFile \"{identity}\"\n"));
        }
        if let Some(jump) = &self.jump {
            text.push_str(&format!("    ProxyJump {jump}\n"));
        }
        text
    }
}

#[cfg(unix)]
fn mode(path: &Path, bits: u32) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(bits))
}

#[cfg(not(unix))]
fn mode(_path: &Path, _bits: u32) -> std::io::Result<()> {
    Ok(())
}

/// Adds a machine at the end of ~/.ssh/config, making the file and its
/// folder, private, where there are none.
pub fn add(entry: &Entry) -> Result<PathBuf> {
    entry.check()?;
    if machines().iter().any(|name| name == &entry.name) {
        bail!(
            "there is already a machine named {} in your SSH settings ({})",
            entry.name,
            config_path().display()
        );
    }
    let folder = ssh_folder();
    if !folder.exists() {
        std::fs::create_dir_all(&folder)
            .with_context(|| format!("cannot make {}", folder.display()))?;
        mode(&folder, 0o700)?;
    }
    let path = config_path();
    let existed = path.exists();
    let before = std::fs::read_to_string(&path).unwrap_or_default();
    let mut text = String::new();
    if !before.is_empty() && !before.ends_with('\n') {
        text.push('\n');
    }
    text.push_str(&entry.text());
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .with_context(|| format!("cannot write to {}", path.display()))?;
    file.write_all(text.as_bytes())
        .with_context(|| format!("cannot write to {}", path.display()))?;
    if !existed {
        mode(&path, 0o600)?;
    }
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_are_split_as_ssh_reads_them() {
        assert_eq!(
            split_line("  Host gpu lab-2 "),
            Some(("host".into(), vec!["gpu".into(), "lab-2".into()]))
        );
        assert_eq!(
            split_line("HostName=10.0.0.5"),
            Some(("hostname".into(), vec!["10.0.0.5".into()]))
        );
        assert_eq!(
            split_line("IdentityFile \"~/my keys/id\""),
            Some(("identityfile".into(), vec!["~/my keys/id".into()]))
        );
        assert_eq!(split_line("# a comment"), None);
        assert_eq!(split_line("   "), None);
    }

    #[test]
    fn only_hosts_with_one_plain_name_are_machines() {
        let text =
            "Host *\n  ServerAliveInterval 30\nHost gpu lab-2 *.example.org !bad\n  User ada\n\
Match host foo\n  User x\nhost  Mixed.Case\nHost gpu\n";
        let mut names = Vec::new();
        hosts_in(text, 0, &mut names);
        assert_eq!(names, ["gpu", "lab-2", "Mixed.Case"]);
    }

    #[test]
    fn file_patterns_match_as_ssh_matches_them() {
        assert!(matches("*.conf", "lab.conf"));
        assert!(matches("*", "anything"));
        assert!(matches("host?", "host1"));
        assert!(!matches("*.conf", "lab.conf.bak"));
        assert!(!matches("host?", "host12"));
    }

    #[test]
    fn an_entry_is_written_plainly_and_checked() {
        let entry = Entry {
            name: "gpu".into(),
            host: "10.0.0.5".into(),
            user: Some("ada".into()),
            port: Some(2222),
            identity: Some("~/.ssh/id lab".into()),
            jump: Some("me@bastion.example.org".into()),
        };
        entry.check().unwrap();
        assert_eq!(
            entry.text(),
            "\n# Added by Zernel ML Studio\nHost gpu\n    HostName 10.0.0.5\n    User ada\n    Port 2222\n    IdentityFile \"~/.ssh/id lab\"\n    ProxyJump me@bastion.example.org\n"
        );
        for bad in [
            Entry {
                name: "-oProxyCommand=x".into(),
                host: "h".into(),
                ..Default::default()
            },
            Entry {
                name: "gpu".into(),
                host: "h\nProxyCommand x".into(),
                ..Default::default()
            },
            Entry {
                name: "gpu".into(),
                host: "h".into(),
                user: Some("a b".into()),
                ..Default::default()
            },
            Entry {
                name: "gpu".into(),
                host: "h".into(),
                identity: Some("x\"".into()),
                ..Default::default()
            },
            Entry {
                name: "gpu".into(),
                host: "h".into(),
                jump: Some("a;b".into()),
                ..Default::default()
            },
            Entry {
                name: "gpu".into(),
                host: "h".into(),
                port: Some(0),
                ..Default::default()
            },
        ] {
            assert!(bad.check().is_err(), "{bad:?}");
        }
    }
}
