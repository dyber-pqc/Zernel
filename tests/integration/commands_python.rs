// Copyright (C) 2026 Dyber, Inc. Proprietary.
//
// The commands that used to hand Python a program it could not read:
// zernel bench, debug oom and checkpoint, profile run, data split, shard
// and benchmark, serve benchmark. These tests start the `zernel` binary.
//
// PyTorch is not needed here. The tests that start Python make sure that
// it finds no PyTorch, and check what zernel says then. What the commands
// measure with PyTorch present is checked by hand (docs/ml-audit.md).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn zernel_bin() -> PathBuf {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.pop(); // tests/ -> workspace root
    let bin = if cfg!(target_os = "windows") {
        path.join("target").join("debug").join("zernel.exe")
    } else {
        path.join("target").join("debug").join("zernel")
    };
    assert!(bin.exists(), "zernel binary not found at {}", bin.display());
    bin
}

/// A Python on this machine, or `None`: the tests that need one say so
/// and pass.
fn python() -> Option<&'static str> {
    ["python3", "python"].into_iter().find(|p| {
        Command::new(p)
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    })
}

/// Runs zernel in `dir` with a home of its own and a Python that has no
/// PyTorch: a `torch.py` that refuses to be imported comes first on its
/// path.
fn zernel_without_torch(dir: &Path, python: &str, args: &[&str]) -> Output {
    let shadow = dir.join("no-torch");
    std::fs::create_dir_all(&shadow).unwrap();
    std::fs::write(
        shadow.join("torch.py"),
        "raise ImportError('no PyTorch in this test')\n",
    )
    .unwrap();
    Command::new(zernel_bin())
        .args(args)
        .current_dir(dir)
        .env("HOME", dir)
        .env("ZERNEL_PYTHON", python)
        .env("PYTHONPATH", &shadow)
        .env_remove("VIRTUAL_ENV")
        .env_remove("CONDA_PREFIX")
        .env("ZERNEL_LOG", "zernel=error")
        .output()
        .expect("failed to execute zernel")
}

fn zernel(dir: &Path, args: &[&str]) -> Output {
    Command::new(zernel_bin())
        .args(args)
        .current_dir(dir)
        .env("HOME", dir)
        .env("ZERNEL_LOG", "zernel=error")
        .output()
        .expect("failed to execute zernel")
}

fn text(output: &Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

#[test]
fn without_pytorch_every_command_says_how_to_get_it_and_fails() {
    let Some(python) = python() else {
        eprintln!("skipped: no python3 on this machine");
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("train.py"), "print('hello')\n").unwrap();
    std::fs::write(dir.path().join("model.pt"), b"not a checkpoint").unwrap();

    let commands: [&[&str]; 9] = [
        &["bench", "all"],
        &["bench", "quick"],
        &["bench", "gpu"],
        &["bench", "dataloader"],
        &["bench", "memory"],
        &["bench", "e2e", "--iterations", "1"],
        &["debug", "oom"],
        &["debug", "checkpoint", "model.pt"],
        &["profile", "run", "train.py"],
    ];
    for args in commands {
        let output = zernel_without_torch(dir.path(), python, args);
        let said = text(&output);
        assert!(
            !output.status.success(),
            "zernel {args:?} claimed success without PyTorch:\n{said}"
        );
        assert!(
            said.contains("PyTorch is not installed"),
            "zernel {args:?}:\n{said}"
        );
        assert!(
            said.trim_end().ends_with("Run: zernel install pytorch"),
            "zernel {args:?}:\n{said}"
        );
        assert!(
            !said.contains("SyntaxError") && !said.contains("Traceback"),
            "zernel {args:?}:\n{said}"
        );
        // The script was not run, and no figure was printed.
        assert!(!said.contains("hello"), "zernel {args:?}:\n{said}");
        assert!(
            !said.contains("FLOPS") && !said.contains("samples/s"),
            "zernel {args:?}:\n{said}"
        );
    }
}

#[test]
fn files_that_are_not_there_are_named_before_python_is_started() {
    let dir = tempfile::tempdir().unwrap();
    for (args, wanted) in [
        (
            &["debug", "checkpoint", "missing.pt"][..],
            "checkpoint not found: missing.pt",
        ),
        (
            &["profile", "run", "missing.py"][..],
            "script not found: missing.py",
        ),
        (
            &["debug", "nan", "missing.py"][..],
            "script not found: missing.py",
        ),
    ] {
        let output = zernel(dir.path(), args);
        assert!(!output.status.success(), "{args:?}");
        assert!(
            text(&output).contains(wanted),
            "{args:?}: {}",
            text(&output)
        );
    }
}

#[test]
fn data_split_writes_new_files_and_leaves_the_file_alone() {
    let dir = tempfile::tempdir().unwrap();
    let mut content = String::from("text,label\n");
    for i in 0..50 {
        content.push_str(&format!("row {i},{}\n", i % 2));
    }
    let file = dir.path().join("reviews.csv");
    std::fs::write(&file, &content).unwrap();

    let output = zernel(dir.path(), &["data", "split", "reviews.csv", "--seed", "7"]);
    let said = text(&output);
    assert!(output.status.success(), "{said}");
    assert!(said.contains("50 rows, seed 7"), "{said}");
    assert!(said.contains("reviews.train.csv"), "{said}");
    assert!(said.contains("itself was not changed"), "{said}");
    assert_eq!(std::fs::read_to_string(&file).unwrap(), content);

    let count = |name: &str| {
        let part = std::fs::read_to_string(dir.path().join(name)).unwrap();
        assert!(part.starts_with("text,label\n"), "{name}");
        part.lines().count() - 1
    };
    assert_eq!(count("reviews.train.csv"), 40);
    assert_eq!(count("reviews.val.csv"), 5);
    assert_eq!(count("reviews.test.csv"), 5);

    // A second run does not replace the first without being told to.
    let again = zernel(dir.path(), &["data", "split", "reviews.csv"]);
    assert!(!again.status.success());
    assert!(text(&again).contains("--force"), "{}", text(&again));
    let forced = zernel(dir.path(), &["data", "split", "reviews.csv", "--force"]);
    assert!(forced.status.success(), "{}", text(&forced));
}

#[test]
fn data_split_refuses_a_folder_without_touching_it() {
    let dir = tempfile::tempdir().unwrap();
    let folder = dir.path().join("images");
    std::fs::create_dir(&folder).unwrap();
    for name in ["a.jpg", "b.jpg", "c.jpg"] {
        std::fs::write(folder.join(name), b"x").unwrap();
    }
    for command in ["split", "shard"] {
        let output = zernel(dir.path(), &["data", command, "images"]);
        assert!(!output.status.success());
        assert!(text(&output).contains("is a folder"), "{}", text(&output));
    }
    let mut names: Vec<String> = std::fs::read_dir(&folder)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(names, ["a.jpg", "b.jpg", "c.jpg"]);
}

#[test]
fn data_shard_deals_the_rows_out() {
    let dir = tempfile::tempdir().unwrap();
    let mut content = String::new();
    for i in 0..10 {
        content.push_str(&format!("{{\"id\": {i}}}\n"));
    }
    std::fs::write(dir.path().join("d.jsonl"), &content).unwrap();
    let output = zernel(
        dir.path(),
        &[
            "data", "shard", "d.jsonl", "--shards", "4", "--out", "shards",
        ],
    );
    let said = text(&output);
    assert!(output.status.success(), "{said}");
    assert!(said.contains("10 rows into 4 files"), "{said}");
    let rows = |i: u32| {
        std::fs::read_to_string(
            dir.path()
                .join("shards")
                .join(format!("d.shard-{i:04}.jsonl")),
        )
        .unwrap()
        .lines()
        .count()
    };
    assert_eq!([rows(0), rows(1), rows(2), rows(3)], [3, 3, 2, 2]);
    assert_eq!(
        std::fs::read_to_string(dir.path().join("d.jsonl")).unwrap(),
        content
    );
}

#[test]
fn data_benchmark_reads_the_path_it_is_given() {
    let dir = tempfile::tempdir().unwrap();
    let data = dir.path().join("data");
    std::fs::create_dir_all(data.join("sub")).unwrap();
    std::fs::write(data.join("a.bin"), vec![0u8; 3000]).unwrap();
    std::fs::write(data.join("sub").join("b.bin"), vec![0u8; 5000]).unwrap();

    let output = zernel(dir.path(), &["data", "benchmark", "data", "--threads", "2"]);
    let said = text(&output);
    assert!(output.status.success(), "{said}");
    assert!(said.contains("Files:    2"), "{said}");
    assert!(said.contains("7.8 KB"), "{said}");

    let nothing = zernel(dir.path(), &["data", "benchmark", "nowhere"]);
    assert!(!nothing.status.success());
    assert!(
        text(&nothing).contains("path not found"),
        "{}",
        text(&nothing)
    );
}

#[test]
fn serve_benchmark_fails_in_words_when_no_server_answers() {
    // A port that was free a moment ago, with nothing listening on it now.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    drop(listener);

    let dir = tempfile::tempdir().unwrap();
    let output = zernel(
        dir.path(),
        &["serve", "benchmark", &address, "--requests", "2"],
    );
    let said = text(&output);
    assert!(!output.status.success(), "{said}");
    assert!(said.contains("No server answered at"), "{said}");
    assert!(!said.contains("Latency"), "{said}");
}

#[test]
fn a_script_that_ends_with_code_3_is_not_taken_for_missing_pytorch() {
    let Some(python) = python() else {
        eprintln!("skipped: no python3 on this machine");
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    // Just enough of a `torch` for `debug nan` to switch its detection on.
    let fake = dir.path().join("fake-torch").join("torch");
    std::fs::create_dir_all(&fake).unwrap();
    std::fs::write(
        fake.join("__init__.py"),
        "class autograd:\n    @staticmethod\n    def set_detect_anomaly(on):\n        print('anomaly detection', on)\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("three.py"),
        "import sys\nprint('arguments', sys.argv[1:])\nsys.exit(3)\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("fine.py"),
        "import sys\nprint('arguments', sys.argv[1:])\n",
    )
    .unwrap();
    let run = |args: &[&str]| {
        Command::new(zernel_bin())
            .args(args)
            .current_dir(dir.path())
            .env("HOME", dir.path())
            .env("ZERNEL_PYTHON", python)
            .env("PYTHONPATH", dir.path().join("fake-torch"))
            .env_remove("VIRTUAL_ENV")
            .env_remove("CONDA_PREFIX")
            .output()
            .expect("failed to execute zernel")
    };

    let failed = run(&["debug", "nan", "three.py", "--lr", "0.1"]);
    let said = text(&failed);
    assert!(!failed.status.success(), "{said}");
    assert!(said.contains("anomaly detection True"), "{said}");
    assert!(said.contains("arguments ['--lr', '0.1']"), "{said}");
    assert!(
        said.contains("The script ended with exit code 3."),
        "{said}"
    );
    assert!(!said.contains("PyTorch is not installed"), "{said}");

    let passed = run(&["debug", "nan", "fine.py", "--epochs", "2"]);
    let said = text(&passed);
    assert!(passed.status.success(), "{said}");
    assert!(said.contains("arguments ['--epochs', '2']"), "{said}");
}
