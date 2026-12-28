// Copyright (C) 2026 Dyber, Inc.
//
// Integration tests for the Zernel CLI workflow.
// These tests invoke the `zernel` binary as a subprocess.

use std::path::PathBuf;
use std::process::Command;

fn zernel_bin() -> PathBuf {
    // Built by `cargo test --workspace` into workspace target/debug/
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

fn run_zernel(args: &[&str]) -> std::process::Output {
    Command::new(zernel_bin())
        .args(args)
        .env("ZERNEL_LOG", "zernel=error")
        .output()
        .expect("failed to execute zernel")
}

fn run_zernel_in(dir: &std::path::Path, args: &[&str]) -> std::process::Output {
    Command::new(zernel_bin())
        .args(args)
        .current_dir(dir)
        .env("ZERNEL_LOG", "zernel=error")
        .output()
        .expect("failed to execute zernel")
}

#[test]
fn zernel_version() {
    let output = run_zernel(&["--version"]);
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("zernel"));
}

#[test]
fn zernel_help() {
    let output = run_zernel(&["--help"]);
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("tools for training, serving and tracking models"));
    assert!(
        !stdout.contains('\u{2014}'),
        "the help has no long dashes: {stdout}"
    );
    assert!(stdout.contains("init"));
    assert!(stdout.contains("install"));
    assert!(stdout.contains("run"));
    assert!(stdout.contains("watch"));
    assert!(stdout.contains("exp"));
    assert!(stdout.contains("model"));
    assert!(stdout.contains("job"));
    assert!(stdout.contains("doctor"));
    assert!(stdout.contains("query"));
}

#[test]
fn zernel_init_creates_project() {
    let tmp = tempfile::tempdir().unwrap();
    let project_name = "test-project";

    // The plain starter is asked for by name: left to itself, init takes
    // the PyTorch one on a machine that has PyTorch.
    let output = run_zernel_in(tmp.path(), &["init", project_name, "--template", "plain"]);
    assert!(
        output.status.success(),
        "init failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let project_dir = tmp.path().join(project_name);
    assert!(project_dir.exists());
    assert!(project_dir.join("zernel.toml").exists());
    assert!(project_dir.join("train.py").exists());
    assert!(project_dir.join("data").exists());
    assert!(project_dir.join("models").exists());
    assert!(project_dir.join("configs").exists());

    // Verify zernel.toml content
    let config = std::fs::read_to_string(project_dir.join("zernel.toml")).unwrap();
    assert!(config.contains(project_name));
    assert!(config.contains("framework = \"none\""));

    // The starter runs as it is, and the run is recorded with its metrics.
    let run = Command::new(zernel_bin())
        .args(["run", "train.py", "--epochs", "3"])
        .current_dir(&project_dir)
        .env("HOME", tmp.path())
        .env("USERPROFILE", tmp.path())
        .env_remove("ZERNEL_PYTHON")
        .env_remove("VIRTUAL_ENV")
        .env_remove("CONDA_PREFIX")
        .env("ZERNEL_LOG", "zernel=error")
        .output()
        .expect("failed to execute zernel");
    let said = String::from_utf8_lossy(&run.stdout);
    assert!(run.status.success(), "the starter failed: {said}");
    assert!(said.contains("accuracy:"), "{said}");
    assert!(said.contains("Done"), "{said}");

    // A second init of the same name writes nothing and says so.
    std::fs::write(project_dir.join("train.py"), "print('mine')\n").unwrap();
    let again = run_zernel_in(tmp.path(), &["init", project_name]);
    assert!(!again.status.success());
    assert!(String::from_utf8_lossy(&again.stderr).contains("already holds a train.py"));
    assert_eq!(
        std::fs::read_to_string(project_dir.join("train.py")).unwrap(),
        "print('mine')\n"
    );
}

#[test]
fn zernel_init_takes_the_pytorch_starter_when_asked() {
    let tmp = tempfile::tempdir().unwrap();
    let output = run_zernel_in(tmp.path(), &["init", "net", "--template", "pytorch"]);
    assert!(output.status.success());
    let script = std::fs::read_to_string(tmp.path().join("net").join("train.py")).unwrap();
    assert!(script.contains("import torch"));
    let config = std::fs::read_to_string(tmp.path().join("net").join("zernel.toml")).unwrap();
    assert!(config.contains("framework = \"pytorch\""));
}

#[test]
fn zernel_init_rejects_path_traversal() {
    let tmp = tempfile::tempdir().unwrap();
    let output = run_zernel_in(tmp.path(), &["init", "../escape"]);
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let combined = format!("{stderr}{stdout}");
    assert!(
        combined.contains("path separator") || combined.contains(".."),
        "expected path traversal error, got: {combined}"
    );
}

#[test]
fn zernel_init_rejects_absolute_path() {
    let tmp = tempfile::tempdir().unwrap();
    let output = run_zernel_in(tmp.path(), &["init", "/tmp/evil"]);
    assert!(!output.status.success());
}

#[test]
fn zernel_exp_list_runs() {
    // Just verify the command runs without crashing.
    // In a fresh HOME it shows "No experiments", but in a real HOME
    // it may show existing experiments — both are valid.
    let output = run_zernel(&["exp", "list"]);
    assert!(output.status.success());
}

#[test]
fn zernel_doctor_runs() {
    let output = run_zernel(&["doctor"]);
    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Zernel Doctor"));
    assert!(stdout.contains("Operating System"));
    assert!(stdout.contains("Python"));
}

#[test]
fn zernel_query_runs() {
    let output = run_zernel(&["query", "SELECT * FROM experiments"]);
    assert!(output.status.success());
}

#[test]
fn zernel_query_invalid_table() {
    let tmp = tempfile::tempdir().unwrap();
    let output = Command::new(zernel_bin())
        .args(["query", "SELECT * FROM nonexistent"])
        .env("HOME", tmp.path())
        .env("USERPROFILE", tmp.path())
        .env("ZERNEL_LOG", "zernel=error")
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Unknown table"));
}

#[test]
fn zernel_query_parse_error() {
    let output = run_zernel(&["query", "not a valid query"]);
    assert!(output.status.success()); // parse error is not a CLI failure
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Parse error") || stdout.contains("parse error"));
}

#[test]
fn zernel_model_list_runs() {
    let output = run_zernel(&["model", "list"]);
    assert!(output.status.success());
}

#[test]
fn zernel_job_list_runs() {
    let output = run_zernel(&["job", "list"]);
    assert!(output.status.success());
}

#[test]
fn zernel_run_with_demo_script() {
    let tmp = tempfile::tempdir().unwrap();

    // Create a tiny Python script that outputs metrics
    let script = tmp.path().join("demo.py");
    std::fs::write(
        &script,
        "print('step: 1 loss: 0.5 accuracy: 0.8')\nprint('step: 2 loss: 0.3 accuracy: 0.9')\n",
    )
    .unwrap();

    let output = Command::new(zernel_bin())
        .args(["run", "demo.py"])
        .current_dir(tmp.path())
        .env("HOME", tmp.path())
        .env("USERPROFILE", tmp.path())
        .env("ZERNEL_LOG", "zernel=error")
        .output()
        .unwrap();

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    // Script may fail if python3 not found, which is OK
    if output.status.success() {
        assert!(stdout.contains("Zernel Run"));
        assert!(stdout.contains("loss"));
        assert!(stdout.contains("Experiment:") || stdout.contains("exp-"));
    } else {
        // Acceptable: python not installed in CI
        assert!(
            stderr.contains("python") || stderr.contains("failed to launch"),
            "unexpected error: {stderr}"
        );
    }
}

#[test]
fn zernel_model_save_and_list() {
    let tmp = tempfile::tempdir().unwrap();
    let model_dir = tmp.path().join("checkpoint");
    std::fs::create_dir_all(&model_dir).unwrap();
    std::fs::write(model_dir.join("model.bin"), b"fake model data").unwrap();

    // Save
    let output = Command::new(zernel_bin())
        .args([
            "model",
            "save",
            &model_dir.to_string_lossy(),
            "--name",
            "testmodel",
            "--tag",
            "v1",
        ])
        .env("HOME", tmp.path())
        .env("USERPROFILE", tmp.path())
        .env("ZERNEL_LOG", "zernel=error")
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "save failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Saved model: testmodel:v1"));

    // List
    let output = Command::new(zernel_bin())
        .args(["model", "list"])
        .env("HOME", tmp.path())
        .env("USERPROFILE", tmp.path())
        .env("ZERNEL_LOG", "zernel=error")
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("testmodel"));
}

// --- The record of a run, as other programs read it ------------------------

/// Runs zernel with a home folder of its own, in that folder.
fn zernel_at(home: &std::path::Path, args: &[&str]) -> std::process::Output {
    Command::new(zernel_bin())
        .args(args)
        .current_dir(home)
        .env("HOME", home)
        .env("USERPROFILE", home)
        .env("ZERNEL_LOG", "zernel=error")
        .output()
        .expect("failed to execute zernel")
}

fn python_is_here() -> bool {
    Command::new("python3").arg("--version").output().is_ok()
}

fn json_of(output: &std::process::Output) -> serde_json::Value {
    let text = String::from_utf8_lossy(&output.stdout);
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("not JSON ({e}): {text}"))
}

#[test]
fn exp_list_json_is_an_empty_list_before_any_run() {
    let tmp = tempfile::tempdir().unwrap();
    let output = zernel_at(tmp.path(), &["exp", "list", "--json"]);
    assert!(output.status.success());
    let json = json_of(&output);
    assert_eq!(json["schema"], 1);
    assert_eq!(json["runs"].as_array().unwrap().len(), 0);
}

#[test]
fn model_list_json_is_an_empty_list_before_any_save() {
    let tmp = tempfile::tempdir().unwrap();
    let output = zernel_at(tmp.path(), &["model", "list", "--json"]);
    assert!(output.status.success());
    let json = json_of(&output);
    assert_eq!(json["schema"], 1);
    assert_eq!(json["models"].as_array().unwrap().len(), 0);
}

#[test]
fn a_model_is_saved_with_its_run_then_signed_and_checked() {
    if !python_is_here() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path();
    std::fs::write(
        home.join("train.py"),
        "import pathlib\nprint('epoch: 1 loss: 0.5')\npathlib.Path('out').mkdir(exist_ok=True)\npathlib.Path('out/model.bin').write_bytes(b'weights')\n",
    )
    .unwrap();
    let run = zernel_at(home, &["run", "train.py", "--lr", "0.1"]);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );

    // No key yet: saved with its origin, not signed, and said so.
    let save = zernel_at(
        home,
        &[
            "model",
            "save",
            "out/model.bin",
            "--name",
            "m",
            "--tag",
            "v1",
        ],
    );
    let said = String::from_utf8_lossy(&save.stdout).to_string();
    assert!(
        save.status.success(),
        "{}",
        String::from_utf8_lossy(&save.stderr)
    );
    assert!(said.contains("Run:     exp-"), "{said}");
    assert!(said.contains("Signed:  no"), "{said}");

    let check = zernel_at(home, &["model", "verify", "m:v1", "--json"]);
    assert!(!check.status.success(), "an unsigned model does not pass");
    let report = json_of(&check);
    assert_eq!(report["schema"], 1);
    assert_eq!(report["state"], "unsigned");
    assert_eq!(report["origin_signed"], false);
    assert_eq!(report["run_known_here"], true);
    let run_origin = &report["origin"]["run"];
    assert_eq!(run_origin["link"], "found");
    assert_eq!(run_origin["script"], "train.py");
    assert_eq!(run_origin["settings"]["lr"], 0.1);
    assert_eq!(run_origin["metrics"]["loss"], 0.5);
    assert_eq!(run_origin["script_sha256"].as_str().unwrap().len(), 64);
    assert!(
        !report["origin"]
            .to_string()
            .contains(&home.display().to_string()),
        "the origin does not carry the home folder: {report}"
    );

    // A run that is named and not there is refused before anything is saved.
    let refused = zernel_at(
        home,
        &[
            "model",
            "save",
            "out/model.bin",
            "--name",
            "m",
            "--tag",
            "v9",
            "--run",
            "exp-20260101-000000-00000000",
        ],
    );
    assert!(!refused.status.success());
    assert!(!home.join(".zernel/models/m/v9").exists());

    // The rest needs ML-DSA, which an OpenSSL before 3.5 does not have.
    if !zernel_at(home, &["pqc", "keygen"]).status.success() {
        eprintln!("skipped: this OpenSSL has no ML-DSA");
        return;
    }
    let sign = zernel_at(home, &["model", "sign", "m:v1"]);
    assert!(
        sign.status.success(),
        "{}",
        String::from_utf8_lossy(&sign.stderr)
    );
    let check = zernel_at(home, &["model", "verify", "m:v1", "--json"]);
    assert!(check.status.success());
    let report = json_of(&check);
    assert_eq!(report["state"], "valid");
    assert_eq!(report["origin_signed"], true);
    assert_eq!(report["signature"]["key_name"], "default");
    assert_eq!(report["signature"]["own_key"], true);
    assert_eq!(report["signature"]["algorithm"], "ML-DSA-65");
    assert_eq!(report["origin"]["run"]["metrics"]["loss"], 0.5);

    let list = json_of(&zernel_at(home, &["model", "list", "--json"]));
    assert_eq!(list["signing"]["available"], true);
    assert_eq!(list["signing"]["keys"][0], "default");
    assert_eq!(list["models"][0]["signature"]["key_name"], "default");
    assert_eq!(
        list["models"][0]["origin"]["run"]["id"],
        report["origin"]["run"]["id"]
    );

    // A file changed after signing.
    let kept = home.join(".zernel/models/m/v1/model.bin");
    std::fs::write(&kept, b"other weights").unwrap();
    let check = zernel_at(home, &["model", "verify", "m:v1", "--json"]);
    assert!(!check.status.success());
    let report = json_of(&check);
    assert_eq!(report["state"], "changed");
    assert_eq!(report["problems"][0], "changed: model.bin");
    let text = zernel_at(home, &["model", "verify", "m:v1"]);
    assert!(!text.status.success());
    assert!(String::from_utf8_lossy(&text.stdout).starts_with("CHANGED: m:v1"));

    // Its origin describes the files that were saved. Signing it over
    // these other files is refused.
    let again = zernel_at(home, &["model", "sign", "m:v1"]);
    assert!(!again.status.success());
    assert!(
        String::from_utf8_lossy(&again.stderr).contains("not the ones that were saved"),
        "{}",
        String::from_utf8_lossy(&again.stderr)
    );

    // Saving under the same name and tag puts the new files in the place
    // of the old ones, none left over, and signs: there is a key now.
    std::fs::create_dir_all(home.join("second")).unwrap();
    std::fs::write(home.join("second/weights.safetensors"), b"new").unwrap();
    let save = zernel_at(
        home,
        &["model", "save", "second", "--name", "m", "--tag", "v1"],
    );
    let said = String::from_utf8_lossy(&save.stdout).to_string();
    assert!(save.status.success());
    assert!(said.contains("Signed:  key 'default'"), "{said}");
    assert!(said.contains("Run:     none found"), "{said}");
    assert!(!kept.exists(), "the file of the model saved before is gone");
    let check = zernel_at(home, &["model", "verify", "m:v1", "--json"]);
    assert!(check.status.success());
    let report = json_of(&check);
    assert_eq!(report["state"], "valid");
    assert!(report["origin"].get("run").is_none());
    assert!(report["run_known_here"].is_null());

    // The folder a model is kept in cannot be saved onto itself.
    let onto_itself = zernel_at(
        home,
        &[
            "model",
            "save",
            ".zernel/models/m/v1",
            "--name",
            "m",
            "--tag",
            "v1",
        ],
    );
    assert!(!onto_itself.status.success());
    assert!(home
        .join(".zernel/models/m/v1/weights.safetensors")
        .exists());
}

#[test]
fn a_run_leaves_a_record_with_settings_history_and_log() {
    if !python_is_here() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(
        tmp.path().join("train.py"),
        "for i in range(1, 6):\n    print(f\"step: {i} loss: {1.0 / i:.4f}\")\n",
    )
    .unwrap();

    let run = zernel_at(
        tmp.path(),
        &[
            "run",
            "train.py",
            "--lr",
            "0.01",
            "--epochs=5",
            "--amp",
            "--api-key",
            "sk-test-123",
        ],
    );
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );

    let list = json_of(&zernel_at(tmp.path(), &["exp", "list", "--json"]));
    let runs = list["runs"].as_array().unwrap();
    assert_eq!(runs.len(), 1);
    let run = &runs[0];
    assert_eq!(run["state"], "done");
    assert_eq!(run["name"], "train");
    assert_eq!(run["script"], "train.py");
    assert_eq!(run["metrics"]["loss"], 0.2);
    assert_eq!(run["hyperparams"]["lr"], 0.01);
    assert_eq!(run["hyperparams"]["epochs"], 5);
    assert_eq!(run["hyperparams"]["amp"], true);
    assert_eq!(run["hyperparams"]["api-key"], "(hidden)");
    assert!(!list.to_string().contains("sk-test-123"));

    let id = run["id"].as_str().unwrap();
    let show = json_of(&zernel_at(tmp.path(), &["exp", "show", id, "--json"]));
    assert_eq!(show["run"]["id"], id);
    assert_eq!(show["series_total"], 5);
    let series = show["series"].as_array().unwrap();
    assert_eq!(series.len(), 5);
    assert_eq!(series[0]["values"]["loss"], 1.0);
    assert_eq!(series[4]["values"]["step"], 5.0);
    let log = show["log_path"].as_str().unwrap();
    assert!(std::fs::read_to_string(log).unwrap().contains("step: 5"));

    let thinned = json_of(&zernel_at(
        tmp.path(),
        &["exp", "show", id, "--json", "--points", "2"],
    ));
    assert_eq!(thinned["series"].as_array().unwrap().len(), 2);
    assert_eq!(thinned["series_total"], 5);

    // Deleting takes the folder of the run with it.
    let folder = std::path::Path::new(log).parent().unwrap().to_path_buf();
    assert!(folder.is_dir());
    assert!(zernel_at(tmp.path(), &["exp", "delete", id])
        .status
        .success());
    assert!(!folder.exists());
    assert!(!zernel_at(tmp.path(), &["exp", "delete", id])
        .status
        .success());
}

/// A program that answers as `nvidia-smi` does, for a machine with one
/// GPU on which every Python process holds 777 MiB.
#[cfg(unix)]
fn stand_in_for_nvidia_smi(dir: &std::path::Path) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::create_dir_all(dir).unwrap();
    let program = dir.join("nvidia-smi");
    std::fs::write(
        &program,
        "#!/bin/sh\ncase \"$1\" in\n--query-gpu=*) echo '0, 50, 1024, 24564' ;;\n--query-compute-apps=*) for d in /proc/[0-9]*; do if grep -q python \"$d/comm\" 2>/dev/null; then echo \"${d#/proc/}, 777\"; fi; done ;;\n*) exit 1 ;;\nesac\n",
    )
    .unwrap();
    std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o755)).unwrap();
}

#[cfg(target_os = "linux")]
#[test]
fn a_run_is_recorded_with_what_it_used_and_what_it_wrote() {
    if !python_is_here() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path();
    std::fs::write(home.join("old.pt"), b"from before the run").unwrap();
    std::fs::write(
        home.join("train.py"),
        "import pathlib, time\nheld = bytearray(40 * 1024 * 1024)\nend = time.time() + 3.5\nwhile time.time() < end:\n    sum(range(20000))\nprint('epoch: 1 loss: 0.5')\npathlib.Path('out').mkdir(exist_ok=True)\npathlib.Path('out/model.pt').write_bytes(b'weights' * 100)\npathlib.Path('out/log.csv').write_text('epoch,loss\\n1,0.5\\n')\n",
    )
    .unwrap();
    stand_in_for_nvidia_smi(&home.join("bin"));
    let path = format!(
        "{}:{}",
        home.join("bin").display(),
        std::env::var("PATH").unwrap_or_default()
    );
    let run = Command::new(zernel_bin())
        .args(["run", "train.py"])
        .current_dir(home)
        .env("HOME", home)
        .env("PATH", &path)
        .env("ZERNEL_LOG", "zernel=error")
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&run.stdout).to_string();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(said.contains("Machine:"), "{said}");
    assert!(
        said.contains("2 files in this folder, 1 that looks like a checkpoint"),
        "{said}"
    );

    let list = json_of(&zernel_at(home, &["exp", "list", "--json"]));
    let listed = &list["runs"][0];
    let id = listed["id"].as_str().unwrap().to_string();
    assert!(listed["note"].is_null());
    assert_eq!(listed["tags"].as_array().unwrap().len(), 0);
    let used = &listed["usage"];
    assert!(used["samples"].as_u64().unwrap() >= 1, "{used}");
    assert!(used["rss_peak_mib"].as_f64().unwrap() > 40.0, "{used}");
    assert!(used["cpu_peak"].as_f64().unwrap() > 30.0, "{used}");
    assert_eq!(used["gpu"]["count"], 1);
    assert_eq!(used["gpu"]["util_mean"], 50.0);
    assert_eq!(used["gpu"]["mem_peak_mib"], 1024.0);
    assert_eq!(
        used["gpu"]["run_mem_peak_mib"], 777.0,
        "the GPU memory of the processes of the run, and of no others"
    );

    let show = json_of(&zernel_at(home, &["exp", "show", &id, "--json"]));
    assert_eq!(show["run"]["usage"], *used);
    let looks = show["usage_series"].as_array().unwrap();
    assert_eq!(looks.len() as u64, used["samples"].as_u64().unwrap());
    assert!(looks[0]["t"].as_f64().unwrap() >= 0.5);
    assert_eq!(looks[0]["gpus"][0]["util"], 50.0);
    assert_eq!(show["script_sha256"].as_str().unwrap().len(), 64);
    assert_eq!(
        std::fs::canonicalize(show["cwd"].as_str().unwrap()).unwrap(),
        std::fs::canonicalize(home).unwrap()
    );
    let files = show["outputs"]["files"].as_array().unwrap();
    assert_eq!(show["outputs"]["truncated"], false);
    assert_eq!(
        files.len(),
        2,
        "what was there before is not listed: {files:?}"
    );
    assert_eq!(files[0]["path"], "out/model.pt");
    assert_eq!(files[0]["checkpoint"], true);
    assert_eq!(files[0]["size_bytes"], 700);
    assert_eq!(files[1]["path"], "out/log.csv");
    assert_eq!(files[1]["checkpoint"], false);

    let text = zernel_at(home, &["exp", "show", &id]);
    let shown = String::from_utf8_lossy(&text.stdout).to_string();
    assert!(shown.contains("Machine:"), "{shown}");
    assert!(
        shown.contains("out/model.pt (700 bytes)  looks like a checkpoint"),
        "{shown}"
    );
}

#[test]
fn a_run_takes_a_note_and_tags_and_is_found_by_them() {
    if !python_is_here() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let home = tmp.path();
    std::fs::write(home.join("a.py"), "print('loss: 0.5')\n").unwrap();
    std::fs::write(home.join("b.py"), "print('loss: 0.4')\n").unwrap();
    assert!(zernel_at(home, &["run", "a.py"]).status.success());
    // Ids are made from the second a run starts in.
    std::thread::sleep(std::time::Duration::from_millis(1100));
    assert!(zernel_at(home, &["run", "b.py"]).status.success());
    let list = json_of(&zernel_at(home, &["exp", "list", "--json"]));
    let runs = list["runs"].as_array().unwrap();
    assert_eq!(runs.len(), 2);
    let (newer, older) = (
        runs[0]["id"].as_str().unwrap(),
        runs[1]["id"].as_str().unwrap(),
    );

    assert!(zernel_at(home, &["exp", "tag", older, "baseline", "keep"])
        .status
        .success());
    assert!(zernel_at(home, &["exp", "tag", newer, "keep"])
        .status
        .success());
    assert!(
        zernel_at(home, &["exp", "note", older, "lr", "too", "high"])
            .status
            .success()
    );
    let noted = zernel_at(home, &["exp", "note", older]);
    assert_eq!(String::from_utf8_lossy(&noted.stdout).trim(), "lr too high");

    let list = json_of(&zernel_at(home, &["exp", "list", "--json"]));
    assert_eq!(list["runs"][1]["note"], "lr too high");
    assert_eq!(list["runs"][1]["tags"][0], "baseline");
    assert_eq!(list["runs"][1]["tags"][1], "keep");
    assert!(list["runs"][0]["note"].is_null());

    let ids = |tag: &str| -> Vec<String> {
        json_of(&zernel_at(home, &["exp", "list", "--json", "--tag", tag]))["runs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|run| run["id"].as_str().unwrap().to_string())
            .collect()
    };
    assert_eq!(ids("baseline"), [older]);
    assert_eq!(ids("keep"), [newer, older]);
    assert!(ids("nobody").is_empty());
    // The newest one with the tag, however many runs came after it.
    let one = json_of(&zernel_at(
        home,
        &["exp", "list", "--json", "--tag", "baseline", "--limit", "1"],
    ));
    assert_eq!(one["runs"][0]["id"], older);

    assert!(zernel_at(home, &["exp", "untag", older, "keep"])
        .status
        .success());
    assert_eq!(ids("keep"), [newer]);
    assert!(zernel_at(home, &["exp", "note", older, "--clear"])
        .status
        .success());
    let show = json_of(&zernel_at(home, &["exp", "show", older, "--json"]));
    assert!(show["run"]["note"].is_null());
    assert_eq!(show["run"]["tags"].as_array().unwrap().len(), 1);

    // What cannot be a tag, and a run that is not there, are refused.
    assert!(!zernel_at(home, &["exp", "tag", older, "two words"])
        .status
        .success());
    assert!(
        !zernel_at(home, &["exp", "tag", "exp-20260101-000000-00000000", "x"])
            .status
            .success()
    );
    assert!(!zernel_at(home, &["exp", "note", "../../etc", "x"])
        .status
        .success());

    // Deleting a run takes its note and tags with it.
    assert!(zernel_at(home, &["exp", "delete", older]).status.success());
    assert!(ids("baseline").is_empty());
}

#[test]
fn a_script_that_fails_is_recorded_as_failed() {
    if !python_is_here() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(
        tmp.path().join("bad.py"),
        "print(\"loss: 0.9\")\nraise SystemExit(3)\n",
    )
    .unwrap();

    let run = zernel_at(tmp.path(), &["run", "bad.py"]);
    assert_eq!(run.status.code(), Some(3));

    let list = json_of(&zernel_at(tmp.path(), &["exp", "list", "--json"]));
    assert_eq!(list["runs"][0]["state"], "failed");
    assert_eq!(list["runs"][0]["metrics"]["loss"], 0.9);
}

#[test]
fn a_script_that_cannot_start_is_not_left_running() {
    let tmp = tempfile::tempdir().unwrap();
    // No python on the path at all.
    let output = Command::new(zernel_bin())
        .args(["run", "train.py"])
        .current_dir(tmp.path())
        .env("HOME", tmp.path())
        .env("USERPROFILE", tmp.path())
        .env("PATH", tmp.path())
        .output()
        .unwrap();
    assert!(!output.status.success());

    let list = json_of(&zernel_at(tmp.path(), &["exp", "list", "--json"]));
    assert_eq!(list["runs"][0]["state"], "failed");
}

#[cfg(unix)]
#[test]
fn a_run_stopped_with_ctrl_c_is_recorded_as_interrupted() {
    if !python_is_here() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(
        tmp.path().join("long.py"),
        "import time\nfor i in range(1, 600):\n    print(f\"step: {i} loss: {1.0 / i:.4f}\")\n    time.sleep(0.1)\n",
    )
    .unwrap();

    // A terminal sends Ctrl+C to every process in its foreground group:
    // zernel and the script both get it. A group of their own stands in
    // for that here.
    use std::os::unix::process::CommandExt;
    let mut child = Command::new(zernel_bin())
        .args(["run", "long.py"])
        .current_dir(tmp.path())
        .env("HOME", tmp.path())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .process_group(0)
        .spawn()
        .unwrap();

    // While it runs, the record says so and the history is already there.
    let mut running = serde_json::Value::Null;
    for _ in 0..50 {
        std::thread::sleep(std::time::Duration::from_millis(200));
        let list = json_of(&zernel_at(tmp.path(), &["exp", "list", "--json"]));
        if list["runs"][0]["metrics"]["loss"].is_number() {
            running = list["runs"][0].clone();
            break;
        }
    }
    assert_eq!(running["state"], "running", "{running}");
    let id = running["id"].as_str().unwrap().to_string();
    let show = json_of(&zernel_at(tmp.path(), &["exp", "show", &id, "--json"]));
    assert!(show["series_total"].as_u64().unwrap() >= 1);

    let started = std::time::Instant::now();
    let status = Command::new("kill")
        .args(["-INT", "--", &format!("-{}", child.id())])
        .status()
        .unwrap();
    assert!(status.success());
    let exit = child.wait().unwrap();
    assert_eq!(exit.code(), Some(130));
    assert!(started.elapsed() < std::time::Duration::from_secs(5));

    let list = json_of(&zernel_at(tmp.path(), &["exp", "list", "--json"]));
    assert_eq!(list["runs"][0]["state"], "interrupted");
    assert!(list["runs"][0]["duration_secs"].is_number());
}

#[cfg(unix)]
#[test]
fn a_stop_signal_to_zernel_alone_still_ends_the_script() {
    if !python_is_here() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    // The script ignores nothing, but it is never told to stop: zernel has
    // to end it after waiting for it.
    std::fs::write(
        tmp.path().join("lonely.py"),
        "import time
print(\"loss: 0.4\")
time.sleep(120)
",
    )
    .unwrap();

    let mut child = Command::new(zernel_bin())
        .args(["run", "lonely.py"])
        .current_dir(tmp.path())
        .env("HOME", tmp.path())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    for _ in 0..50 {
        std::thread::sleep(std::time::Duration::from_millis(200));
        let list = json_of(&zernel_at(tmp.path(), &["exp", "list", "--json"]));
        if list["runs"][0]["metrics"]["loss"].is_number() {
            break;
        }
    }

    let status = Command::new("kill")
        .args(["-TERM", &child.id().to_string()])
        .status()
        .unwrap();
    assert!(status.success());
    let exit = child.wait().unwrap();
    assert_eq!(exit.code(), Some(130));

    let list = json_of(&zernel_at(tmp.path(), &["exp", "list", "--json"]));
    assert_eq!(list["runs"][0]["state"], "interrupted");
    let left = Command::new("pgrep")
        .args(["-f", "lonely.py"])
        .output()
        .unwrap();
    assert!(left.stdout.is_empty(), "the script is still running");
}

#[cfg(unix)]
#[test]
fn a_run_that_is_killed_outright_reads_as_interrupted() {
    if !python_is_here() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(
        tmp.path().join("sleeper.py"),
        "import time\nprint(\"loss: 0.7\")\ntime.sleep(60)\n",
    )
    .unwrap();

    let mut child = Command::new(zernel_bin())
        .args(["run", "sleeper.py"])
        .current_dir(tmp.path())
        .env("HOME", tmp.path())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();

    for _ in 0..50 {
        std::thread::sleep(std::time::Duration::from_millis(200));
        let list = json_of(&zernel_at(tmp.path(), &["exp", "list", "--json"]));
        if list["runs"][0]["state"] == "running" {
            break;
        }
    }

    // SIGKILL gives zernel no chance to finish the record.
    child.kill().unwrap();
    child.wait().unwrap();
    // The script was told nothing: end it too, so the test leaves nothing
    // behind.
    let _ = Command::new("pkill").args(["-f", "sleeper.py"]).status();

    let list = json_of(&zernel_at(tmp.path(), &["exp", "list", "--json"]));
    assert_eq!(list["runs"][0]["state"], "interrupted");
}

// --- Error output and dataset summaries -----------------------------------

#[test]
fn what_a_failing_script_says_is_kept_and_reported() {
    if !python_is_here() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(
        tmp.path().join("crash.py"),
        "print(\"loss: 0.9\")\nraise ValueError(\"the learning rate must be positive\")\n",
    )
    .unwrap();

    let run = zernel_at(tmp.path(), &["run", "crash.py"]);
    assert!(!run.status.success());

    let list = json_of(&zernel_at(tmp.path(), &["exp", "list", "--json"]));
    let id = list["runs"][0]["id"].as_str().unwrap();
    let show = json_of(&zernel_at(tmp.path(), &["exp", "show", id, "--json"]));
    assert_eq!(show["run"]["state"], "failed");
    let tail: Vec<&str> = show["log_tail"]
        .as_array()
        .unwrap()
        .iter()
        .map(|line| line.as_str().unwrap())
        .collect();
    assert!(tail.contains(&"loss: 0.9"), "{tail:?}");
    assert!(
        tail.iter()
            .any(|line| line.contains("ValueError: the learning rate must be positive")),
        "{tail:?}"
    );
}

#[test]
fn a_dataset_is_summarised_as_json() {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(
        tmp.path().join("reviews.csv"),
        "text,label\n\"good, really\",pos\nbad,neg\nbad,neg\n,pos\n",
    )
    .unwrap();

    let output = zernel_at(tmp.path(), &["data", "profile", "reviews.csv", "--json"]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let json = json_of(&output);
    assert_eq!(json["schema"], 1);
    assert_eq!(json["format"], "csv");
    assert_eq!(json["rows"], 4);
    assert_eq!(json["duplicate_rows"], 1);
    assert_eq!(json["label_column"], "label");
    assert_eq!(json["columns"][0]["name"], "text");
    assert_eq!(json["columns"][0]["missing"], 1);
    assert_eq!(json["preview"]["rows"][0][0], "good, really");

    let text = zernel_at(tmp.path(), &["data", "profile", "reviews.csv"]);
    let text = String::from_utf8_lossy(&text.stdout);
    assert!(text.contains("4 rows, 2 columns"), "{text}");
    assert!(text.contains("exact copy"), "{text}");
}

#[test]
fn the_rows_of_a_dataset_are_given_a_page_at_a_time() {
    let tmp = tempfile::tempdir().unwrap();
    let mut content = String::from("id,text\n");
    for i in 0..250 {
        content.push_str(&format!("{i},\"line {i}, with a comma\"\n"));
    }
    std::fs::write(tmp.path().join("big.csv"), content).unwrap();

    let first = zernel_at(
        tmp.path(),
        &["data", "rows", "big.csv", "--json", "--count", "100"],
    );
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    let json = json_of(&first);
    assert_eq!(json["schema"], 1);
    assert_eq!(json["format"], "csv");
    assert_eq!(json["columns"][1], "text");
    assert_eq!(json["rows"].as_array().unwrap().len(), 100);
    assert_eq!(json["rows"][0][1], "line 0, with a comma");
    assert_eq!(json["more"], true);
    assert!(json["total"].is_null(), "not known before the end");

    let last = json_of(&zernel_at(
        tmp.path(),
        &[
            "data", "rows", "big.csv", "--json", "--from", "200", "--count", "100",
        ],
    ));
    assert_eq!(last["from"], 200);
    assert_eq!(last["rows"].as_array().unwrap().len(), 50);
    assert_eq!(last["rows"][49][0], "249");
    assert_eq!(last["total"], 250);
    assert_eq!(last["more"], false);

    let text = zernel_at(
        tmp.path(),
        &["data", "rows", "big.csv", "--from", "10", "--count", "2"],
    );
    let text = String::from_utf8_lossy(&text.stdout);
    assert!(
        text.starts_with("id\ttext\n10\tline 10, with a comma\n"),
        "{text}"
    );
    assert!(text.contains("Rows 11 to 12. There are more."), "{text}");

    // What is not a data file, and a folder, are refused.
    std::fs::write(tmp.path().join("notes.txt"), "x").unwrap();
    let refused = zernel_at(tmp.path(), &["data", "rows", "notes.txt", "--json"]);
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains(".parquet"));
    assert!(!zernel_at(tmp.path(), &["data", "rows", ".", "--json"])
        .status
        .success());
}

#[test]
fn a_dataset_this_cannot_read_is_refused_not_guessed_at() {
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(tmp.path().join("sheet.xlsx"), b"PK").unwrap();

    let json = zernel_at(tmp.path(), &["data", "profile", "sheet.xlsx", "--json"]);
    assert!(!json.status.success());
    let said = String::from_utf8_lossy(&json.stderr).to_string();
    assert!(
        said.contains(".csv, .tsv, .jsonl, .ndjson and .parquet"),
        "{said}"
    );

    // Without --json a file of another kind is still counted, not read.
    let text = zernel_at(tmp.path(), &["data", "profile", "sheet.xlsx"]);
    assert!(text.status.success());
    let shown = String::from_utf8_lossy(&text.stdout).to_string();
    assert!(
        shown.contains("Summaries are made of .csv, .tsv, .jsonl, .ndjson and .parquet files."),
        "{shown}"
    );

    // A file that is named as Parquet and is not.
    std::fs::write(tmp.path().join("data.parquet"), b"PAR1").unwrap();
    for args in [
        &["data", "profile", "data.parquet", "--json"][..],
        &["data", "profile", "data.parquet"][..],
        &["data", "rows", "data.parquet", "--json"][..],
    ] {
        let refused = zernel_at(tmp.path(), args);
        assert!(!refused.status.success(), "{args:?}");
        let said = String::from_utf8_lossy(&refused.stderr).to_string();
        assert!(
            said.contains("could not be read as a Parquet file"),
            "{args:?}: {said}"
        );
    }
}

#[cfg(unix)]
#[test]
fn a_reader_that_stops_reading_ends_zernel_without_a_panic() {
    use std::io::Read;
    let tmp = tempfile::tempdir().unwrap();
    // Enough output to outgrow the pipe: the reader takes one byte and goes.
    std::fs::write(
        tmp.path().join("big.csv"),
        format!(
            "a,b\n{}",
            "1,some text that makes the rows long enough to matter\n".repeat(4000)
        ),
    )
    .unwrap();

    let mut child = Command::new(zernel_bin())
        .args(["data", "profile", "big.csv", "--json", "--rows", "4000"])
        .current_dir(tmp.path())
        .env("HOME", tmp.path())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdout = child.stdout.take().unwrap();
    let mut one = [0u8; 1];
    stdout.read_exact(&mut one).unwrap();
    drop(stdout);

    let output = child.wait_with_output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!stderr.contains("panicked"), "{stderr}");
    assert!(!stderr.contains("Broken pipe"), "{stderr}");
}

// --- The tool server, as an assistant uses it -------------------------------

/// Sends `messages` to `zernel mcp` one per line, closes its input, and
/// gives what it answered, one message per line.
fn mcp_session(
    home: &std::path::Path,
    args: &[&str],
    messages: &[serde_json::Value],
) -> Vec<serde_json::Value> {
    use std::io::Write;
    let mut child = Command::new(zernel_bin())
        .arg("mcp")
        .args(args)
        .current_dir(home)
        .env("HOME", home)
        .env("USERPROFILE", home)
        .env("ZERNEL_LOG", "zernel=warn")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("failed to start zernel mcp");
    {
        let input = child.stdin.as_mut().unwrap();
        for message in messages {
            writeln!(input, "{message}").unwrap();
        }
    }
    drop(child.stdin.take());
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap_or_else(|e| panic!("not JSON ({e}): {line}")))
        .collect()
}

#[test]
fn an_assistant_learns_from_the_tool_server_when_a_loss_stopped_being_a_number() {
    if !python_is_here() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    std::fs::write(
        tmp.path().join("train.py"),
        "for i in range(1, 7):\n    loss = 0.5 * i if i < 5 else float('nan')\n    print(f\"step {i} loss: {loss} lr: 1e-05\")\n",
    )
    .unwrap();
    std::fs::create_dir_all(tmp.path().join("data")).unwrap();
    std::fs::write(tmp.path().join("data").join("a.csv"), "x,y\n1,2\n").unwrap();
    let run = zernel_at(tmp.path(), &["run", "train.py", "--lr", "1e-05"]);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );

    // The record keeps no loss that is not one, and no stale one either.
    let list = json_of(&zernel_at(tmp.path(), &["exp", "list", "--json"]));
    let id = list["runs"][0]["id"].as_str().unwrap().to_string();
    assert!(list["runs"][0]["metrics"].get("loss").is_none(), "{list}");
    assert_eq!(list["runs"][0]["metrics"]["learning_rate"], 1e-05);
    let show = json_of(&zernel_at(tmp.path(), &["exp", "show", &id, "--json"]));
    assert_eq!(
        show["series"][4]["not_numbers"],
        serde_json::json!(["loss"])
    );

    let call = |n: u64, name: &str, arguments: serde_json::Value| serde_json::json!({"jsonrpc": "2.0", "id": n, "method": "tools/call", "params": {"name": name, "arguments": arguments}});
    let replies = mcp_session(
        tmp.path(),
        &[],
        &[
            serde_json::json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}}}),
            serde_json::json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            serde_json::json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
            call(3, "get_run", serde_json::json!({"run_id": id})),
            call(4, "list_datasets", serde_json::json!({})),
        ],
    );
    assert_eq!(replies.len(), 4, "{replies:?}");
    assert_eq!(replies[0]["result"]["protocolVersion"], "2025-06-18");
    assert_eq!(replies[1]["result"]["tools"].as_array().unwrap().len(), 9);
    let run_text = replies[2]["result"]["content"][0]["text"].as_str().unwrap();
    assert!(
        run_text.contains("loss has none, as its last reading was not a number"),
        "{run_text}"
    );
    assert!(
        run_text.contains("Not a number (NaN or infinite) in 2 readings"),
        "{run_text}"
    );
    assert!(
        run_text.contains("| step 6 loss: nan lr: 1e-05"),
        "{run_text}"
    );
    let data = replies[3]["result"]["content"][0]["text"].as_str().unwrap();
    assert!(data.contains("data/a.csv (8 bytes)"), "{data}");

    // With no folder for data, none is read; and nothing it did wrote a
    // model registry.
    let replies = mcp_session(
        tmp.path(),
        &["--no-data"],
        &[
            call(
                1,
                "summarise_dataset",
                serde_json::json!({"path": "data/a.csv"}),
            ),
            call(2, "list_models", serde_json::json!({})),
        ],
    );
    assert_eq!(replies[0]["result"]["isError"], true);
    assert!(replies[0]["result"]["content"][0]["text"]
        .as_str()
        .unwrap()
        .contains("no folder to read data files in"));
    assert!(!tmp.path().join(".zernel").join("models").exists());
}
