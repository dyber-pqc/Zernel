// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! Which Python Zernel starts.
//!
//! `zernel install` puts ML tools into one Python environment of the user,
//! `~/.zernel/ml-env`. Every command that starts Python asks here for the
//! interpreter, so that a script run with `zernel run` finds what
//! `zernel install` installed.
//!
//! The order:
//!
//! 1. `ZERNEL_PYTHON`, when set: the user names the interpreter.
//! 2. An environment the user has activated (`VIRTUAL_ENV` or
//!    `CONDA_PREFIX`): the `python3` on the path is then theirs.
//! 3. The Zernel environment, when it exists.
//! 4. `python3`, then `python`, on the path.

use std::ffi::OsString;
use std::path::PathBuf;

/// Where an interpreter was found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// Named in `ZERNEL_PYTHON`.
    Named,
    /// An environment the user activated.
    Activated,
    /// The environment `zernel install` keeps.
    ZernelEnv,
    /// The Python of the system.
    System,
}

impl Source {
    /// In words, for `zernel doctor` and `zernel env show`.
    pub fn describe(self) -> &'static str {
        match self {
            Source::Named => "named in ZERNEL_PYTHON",
            Source::Activated => "the environment you activated",
            Source::ZernelEnv => "the Zernel ML environment",
            Source::System => "the Python of the system",
        }
    }
}

/// The interpreter to start, and where it was found.
#[derive(Debug, Clone)]
pub struct Interpreter {
    pub program: OsString,
    pub source: Source,
}

/// The folder of the Zernel ML environment, whether or not it exists yet.
/// `ZERNEL_ML_ENV` moves it (the tests use that).
pub fn env_dir() -> PathBuf {
    if let Some(dir) = std::env::var_os("ZERNEL_ML_ENV").filter(|v| !v.is_empty()) {
        return PathBuf::from(dir);
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".zernel")
        .join("ml-env")
}

/// The interpreter of the Zernel ML environment, if the environment exists.
pub fn env_python() -> Option<PathBuf> {
    let python = env_dir().join("bin").join("python");
    python.is_file().then_some(python)
}

/// The Python of the system: `python3`, or `python` where only that exists.
pub fn system_python() -> OsString {
    for candidate in ["python3", "python"] {
        if on_path(candidate) {
            return candidate.into();
        }
    }
    "python3".into()
}

/// The interpreter every Zernel command starts. It is chosen once, when
/// the program starts, from the environment the user started it in.
pub fn interpreter() -> Interpreter {
    static CHOSEN: std::sync::OnceLock<Interpreter> = std::sync::OnceLock::new();
    CHOSEN
        .get_or_init(|| {
            resolve(
                std::env::var_os("ZERNEL_PYTHON"),
                std::env::var_os("VIRTUAL_ENV").is_some()
                    || std::env::var_os("CONDA_PREFIX").is_some(),
                env_python(),
            )
        })
        .clone()
}

/// Makes the programs Zernel starts find the Zernel ML environment, as if
/// the user had activated it: its `bin` folder goes first on the path, so
/// `python3`, `pip`, `jupyter`, `torchrun` and whatever else was installed
/// there are the ones that run.
///
/// It does nothing when the user named an interpreter or activated an
/// environment of their own, and nothing when the Zernel environment does
/// not exist yet. Call it once, first thing, before any thread is started:
/// it changes the environment of this process.
pub fn enter_environment() {
    if interpreter().source != Source::ZernelEnv {
        return;
    }
    let dir = env_dir();
    let mut path = vec![dir.join("bin")];
    if let Some(current) = std::env::var_os("PATH") {
        path.extend(std::env::split_paths(&current));
    }
    if let Ok(joined) = std::env::join_paths(path) {
        std::env::set_var("PATH", joined);
    }
    std::env::set_var("VIRTUAL_ENV", dir);
}

fn resolve(named: Option<OsString>, activated: bool, zernel_env: Option<PathBuf>) -> Interpreter {
    if let Some(program) = named.filter(|v| !v.is_empty()) {
        return Interpreter {
            program,
            source: Source::Named,
        };
    }
    if activated {
        return Interpreter {
            program: system_python(),
            source: Source::Activated,
        };
    }
    if let Some(python) = zernel_env {
        return Interpreter {
            program: python.into_os_string(),
            source: Source::ZernelEnv,
        };
    }
    Interpreter {
        program: system_python(),
        source: Source::System,
    }
}

/// A command that starts the interpreter.
pub fn command() -> std::process::Command {
    std::process::Command::new(interpreter().program)
}

/// The same for commands that are awaited.
pub fn tokio_command() -> tokio::process::Command {
    tokio::process::Command::new(interpreter().program)
}

/// The interpreter as text, for messages.
pub fn display() -> String {
    interpreter().program.to_string_lossy().into_owned()
}

/// Runs a Python program that is part of Zernel, with arguments, and lets
/// its output through. The program is passed whole to `-c`: it is a file in
/// `zernel-cli/python/`, kept as it is written there, so it may span lines
/// and is checked by the tests. File names and other values go in as
/// arguments (`sys.argv[1:]`), never into the program text.
pub fn run_script(script: &str, args: &[&str]) -> std::io::Result<std::process::ExitStatus> {
    command().arg("-c").arg(script).args(args).status()
}

/// True when the interpreter can import a module.
pub fn can_import(module: &str) -> bool {
    command()
        .args(["-c", "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec(sys.argv[1]) else 1)"])
        .arg(module)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn on_path(program: &str) -> bool {
    let Some(path) = std::env::var_os("PATH") else {
        return false;
    };
    std::env::split_paths(&path).any(|dir| dir.join(program).is_file())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_named_interpreter_wins() {
        let found = resolve(
            Some("/opt/py/bin/python".into()),
            true,
            Some(PathBuf::from("/home/u/.zernel/ml-env/bin/python")),
        );
        assert_eq!(found.source, Source::Named);
        assert_eq!(found.program, OsString::from("/opt/py/bin/python"));
    }

    #[test]
    fn an_empty_name_is_no_name() {
        let found = resolve(Some("".into()), false, None);
        assert_eq!(found.source, Source::System);
    }

    #[test]
    fn an_activated_environment_comes_before_the_zernel_one() {
        let found = resolve(
            None,
            true,
            Some(PathBuf::from("/home/u/.zernel/ml-env/bin/python")),
        );
        assert_eq!(found.source, Source::Activated);
    }

    #[test]
    fn the_zernel_environment_comes_before_the_system() {
        let found = resolve(
            None,
            false,
            Some(PathBuf::from("/home/u/.zernel/ml-env/bin/python")),
        );
        assert_eq!(found.source, Source::ZernelEnv);
        assert_eq!(
            found.program,
            OsString::from("/home/u/.zernel/ml-env/bin/python")
        );
    }

    #[test]
    fn without_any_of_them_it_is_the_system_python() {
        assert_eq!(resolve(None, false, None).source, Source::System);
    }
}
