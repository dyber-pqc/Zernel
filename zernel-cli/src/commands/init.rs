// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! zernel init: a new project with a training script that runs as it is.

use crate::validation;
use anyhow::{bail, Context, Result};
use clap::ValueEnum;
use std::fs;
use std::path::Path;
use tracing::info;

const STARTER_PYTORCH: &str = include_str!("../../python/starter_pytorch.py");
const STARTER_PLAIN: &str = include_str!("../../python/starter_plain.py");

/// The training script a new project starts with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum Template {
    /// A small network trained with PyTorch
    Pytorch,
    /// A script that needs nothing but Python
    Plain,
}

impl Template {
    fn script(self) -> &'static str {
        match self {
            Template::Pytorch => STARTER_PYTORCH,
            Template::Plain => STARTER_PLAIN,
        }
    }

    fn describe(self) -> &'static str {
        match self {
            Template::Pytorch => "a small network trained with PyTorch",
            Template::Plain => "a starter that needs nothing but Python",
        }
    }
}

/// Makes a new project folder. `template` decides the starter script; left
/// out, it is the PyTorch one where PyTorch can be imported by the Python
/// that Zernel starts, and the plain one otherwise.
pub async fn run(name: &str, template: Option<Template>) -> Result<()> {
    validation::validate_project_path(name)?;
    info!(name, "initializing project");

    let template = template.unwrap_or_else(|| {
        if crate::python::can_import("torch") {
            Template::Pytorch
        } else {
            Template::Plain
        }
    });
    write_project(Path::new(name), name, template)?;

    println!("New Zernel project: {name}/");
    println!("  train.py      {}", template.describe());
    println!("  zernel.toml   the project's settings");
    println!("  data/         for datasets");
    println!("  models/       for checkpoints");
    println!();
    println!("Next: cd {name} && zernel run train.py");
    if template == Template::Plain {
        println!(
            "For a PyTorch starter: zernel install pytorch, then zernel init <name> --template pytorch"
        );
    }
    Ok(())
}

/// Writes the files of a project. Nothing that is already there is
/// replaced: a folder that holds a `train.py` or a `zernel.toml` is refused
/// before anything is written.
fn write_project(dir: &Path, name: &str, template: Template) -> Result<()> {
    for file in ["train.py", "zernel.toml"] {
        if dir.join(file).exists() {
            bail!(
                "{} already holds a {file}. Nothing was written. Choose another name.",
                dir.display()
            );
        }
    }
    for folder in ["data", "models", "configs", "scripts"] {
        fs::create_dir_all(dir.join(folder))
            .with_context(|| format!("could not create {}", dir.join(folder).display()))?;
    }

    let framework = match template {
        Template::Pytorch => "pytorch",
        Template::Plain => "none",
    };
    let config = format!(
        "[project]\nname = \"{name}\"\nversion = \"0.1.0\"\n\n\
         [training]\nframework = \"{framework}\"\ngpus = \"auto\"\n\n\
         [tracking]\nenabled = true\nauto_log = true\n"
    );
    fs::write(dir.join("zernel.toml"), config).context("could not write zernel.toml")?;
    fs::write(dir.join("train.py"), template.script()).context("could not write train.py")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_project_gets_its_files_and_the_starter_asked_for() {
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path().join("demo");
        write_project(&project, "demo", Template::Plain).unwrap();
        for folder in ["data", "models", "configs", "scripts"] {
            assert!(project.join(folder).is_dir(), "{folder}");
        }
        let config = fs::read_to_string(project.join("zernel.toml")).unwrap();
        assert!(config.contains("name = \"demo\""));
        assert!(config.contains("framework = \"none\""));
        let script = fs::read_to_string(project.join("train.py")).unwrap();
        assert_eq!(script, STARTER_PLAIN);
        assert!(!script.contains("import torch"));

        let other = dir.path().join("with-torch");
        write_project(&other, "with-torch", Template::Pytorch).unwrap();
        assert!(fs::read_to_string(other.join("train.py"))
            .unwrap()
            .contains("import torch"));
        assert!(fs::read_to_string(other.join("zernel.toml"))
            .unwrap()
            .contains("framework = \"pytorch\""));
    }

    #[test]
    fn nothing_that_is_there_is_replaced() {
        let dir = tempfile::tempdir().unwrap();
        let project = dir.path().join("mine");
        fs::create_dir_all(&project).unwrap();
        fs::write(project.join("train.py"), "print('my own work')\n").unwrap();

        let refused = write_project(&project, "mine", Template::Plain).unwrap_err();
        assert!(refused.to_string().contains("already holds a train.py"));
        assert_eq!(
            fs::read_to_string(project.join("train.py")).unwrap(),
            "print('my own work')\n"
        );
        assert!(
            !project.join("zernel.toml").exists(),
            "nothing is written when the folder is refused"
        );
        assert!(!project.join("data").exists());
    }

    #[test]
    fn both_starters_print_what_zernel_run_reads() {
        for script in [STARTER_PYTORCH, STARTER_PLAIN] {
            assert!(script.contains("epoch: {epoch} loss: "));
            assert!(script.contains("accuracy: "));
            assert!(script.contains("--lr"));
            assert!(script.contains("Not real data"));
        }
    }
}
