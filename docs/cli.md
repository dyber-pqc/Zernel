# Zernel CLI Reference

> Copyright (C) 2026 Dyber, Inc.

## Overview

The `zernel` CLI is a terminal-native development environment for ML/LLM workloads. It provides experiment tracking, model management, a live training dashboard, distributed job orchestration, and a SQL-like query language -- all from the terminal.

## Installation

```bash
cargo install --path zernel-cli

# Or from a release binary
# curl -fsSL https://get.zernel.dev | sh
```

## Commands

### `zernel init <name>`

Makes a new project folder with a training script that runs as it is.

```bash
zernel init my-project
zernel init my-project --template pytorch
cd my-project && zernel run train.py
```

Creates:
```
my-project/
  zernel.toml   # Project configuration
  train.py      # Starter training script
  data/         # Dataset directory
  models/       # Model checkpoints
  configs/      # Training configs
  scripts/      # Utility scripts
```

`train.py` trains on made-up points, so that there is something to run
before your own data is here, and prints its loss and accuracy for every
epoch, which `zernel run` records. There are two starters:

| Template | What it is |
|---|---|
| `pytorch` | A small network trained with PyTorch. It runs on a GPU when PyTorch finds one, and saves its weights under `models/` |
| `plain` | A line fitted with nothing but what comes with Python |

Without `--template`, the PyTorch starter is written where the Python
that Zernel starts can import PyTorch, and the plain one otherwise.

Nothing that is already there is replaced: a folder that holds a
`train.py` or a `zernel.toml` is refused before anything is written.

### `zernel run <script> [args...]`

Run a training script with automatic experiment tracking.

```bash
zernel run train.py
zernel run train.py --epochs 10 --lr 0.001
```

What happens:
1. Creates a new experiment entry in the local SQLite store
2. Records the git commit hash (if in a git repo)
3. Records the named arguments as the settings of the run: `--epochs 10
   --lr 0.001 --amp` gives `epochs = 10`, `lr = 0.001` and `amp = true`.
   The value of an argument whose name suggests a secret (`--api-key`,
   `--token`, `--password` and the like) is not kept: `(hidden)` is
   recorded in its place
4. Launches the script via Python, with its output unbuffered so that
   metrics arrive as they are printed
5. Shows what the script prints and keeps its standard output in
   `output.log`
6. Extracts metrics from that output (loss, accuracy, lr, throughput, etc.)
   and appends every reading to `metrics.jsonl`, the history of the run
7. Brings the latest value of each metric in the store up to date about
   once a second
8. Looks every few seconds at what the script, and everything it started,
   is using of the machine, and keeps each look in `usage.jsonl`: see
   below
9. On completion, records final status and duration, and lists the files
   that were written in the folder it was started in: see below

A run ends as `Done`, `Failed` (the script exited with an error) or
`Interrupted`. Ctrl+C, a closed terminal and SIGTERM all interrupt: zernel
waits up to 10 seconds for the script to stop, ends it if it has not,
finishes the record and exits with code 130. A run whose zernel was killed
outright, or whose machine lost power, is also reported as `Interrupted`
and not as running for ever.

**What a run used of the machine.** The looks are at the processes of
the run only. Each one notes the processor time they used since the look
before, in percent of one core (400 is four cores kept busy), and the
memory they hold in RAM. Where `nvidia-smi` is on the path, it also notes
how busy each GPU of the machine is and how much of its memory is in use,
by whoever is using it, and the GPU memory the processes of the run hold.
The looks come every 2 seconds at first, every 5 after ten minutes and
every 15 after an hour. At the end the means and the peaks are kept in
`usage.json`, and `zernel run` prints them in a line.

These are looks, not a meter. What happens between two of them is not
seen, and a run that is over within a second has none. The processor and
memory figures come from `/proc` and are there on Linux only. A figure
that could not be read is left out. It is never written as zero. The GPU
part has been tried against a stand-in for `nvidia-smi` and not on a
machine with a GPU.

**The files a run wrote.** When a run ends, `zernel run` looks through
the folder it was started in for files that were written while it was
going, and keeps the list in `outputs.json`: path, size, time, and
whether the name ends as model weights do (`.pt`, `.safetensors`,
`.ckpt`, `.gguf`, `.onnx` and the like). It is a look at the folder, not
a trace of the script: a file another program wrote there in that time is
listed too, and a file the script wrote somewhere else is not. Hidden
folders, `__pycache__`, `node_modules` and virtual environments are
passed over. The look is bounded (8 folders deep, 50,000 entries, 3
seconds, 200 files listed), and the list says when a bound was reached.

**Recognized metric patterns:**
- `loss: 1.234` or `loss=1.234`
- `accuracy: 0.95` or `acc=0.95`
- `grad_norm: 0.89`
- `learning_rate: 3e-4` or `lr=0.001`
- `throughput: 412` or `samples/s: 412`
- `epoch: 5` or `step: 4821`
- `perplexity: 12.3` or `ppl: 12.3`
- `eval_loss: 1.1`
- The same names in a printed dict, as the Trainer of Hugging Face
  prints them: `{'loss': 0.69, 'learning_rate': 4.5e-05, 'epoch': 0.25}`

A value is read as Python prints numbers: `0.5`, `-0.5`, `1.5e-05`, and
also `nan` and `inf`. Before 2026-11-16 a value in powers of ten was read
only up to its `e` (a loss of `1.5e-05` as 1.5; the learning rate was
read whole), a value in a printed dict was not read, and `nan` was not
read at all.

**A metric that stops being a number.** A reading of NaN or infinity
cannot be kept as a number in JSON. The history keeps it by name, so
that it says when the loss stopped being one (see `not_numbers` under
JSON output). In the record of the run, a metric whose last reading was
not a number has no value at all: its last number would say that the run
ended well. `zernel run` prints it as `NaN` at the end.

### `zernel watch`

Full-screen view of what `zerneld` reports about this machine's GPUs.

```bash
zernel watch          # this machine, from zerneld
zernel watch --demo   # built-in, invented figures, to see the screen
```

The title says where the figures come from, as `zerneld` states it:

| Title | Meaning |
|---|---|
| `[LIVE: this machine, from nvidia-smi]` | One bar for each GPU: memory in use |
| `[NO GPU TELEMETRY]` | `zerneld` found no NVIDIA driver. No figures are shown |
| `[SIMULATED: invented figures, zerneld --simulate]` | `zerneld` was started with `--simulate` |
| `[DEMO: invented figures]` | `zernel watch --demo` |

If `zerneld` is not running, `zernel watch` says so and exits. It does not fall back to made-up figures.

Two panels say "not measured" rather than show a zero: training loss and steps (this screen has no feed from a run), and CUDA, NCCL and DataLoader timings (they need the eBPF probes, which are not part of the build). See [ml-audit.md](ml-audit.md).

Keyboard shortcuts:
- `q` / `Esc`: quit
- `r`: reset

### `zernel run --on <machine> <script> [args...]`

The same, on a machine of your SSH settings: the folder is copied there,
the script runs there, and the run is recorded here with what it printed,
its metrics and what it used of that machine. `zernel run --attach <id>`
follows a run on a machine again after zernel let go of it.

```bash
zernel run --on gpu train.py --epochs 10
zernel run --on gpu --python ~/venvs/train/bin/python train.py
zernel run --attach exp-20261117-100000-abcd1234
```

The options of zernel come before the script; what follows it is the
script's. See [remote-machines.md](remote-machines.md).

### `zernel machine`

The machines of `~/.ssh/config`, for `zernel run --on`.

| Command | What it does |
|---|---|
| `zernel machine list [--json]` | The machines, with what the last check found |
| `zernel machine add <name> --host <host> [--user] [--port] [--identity] [--jump]` | Adds a machine to `~/.ssh/config` |
| `zernel machine host-key <name>` | Shows the host key the machine offers, without logging in or trusting it |
| `zernel machine trust <name> --fingerprint SHA256:...` | Trusts that key, once its fingerprint is checked with whoever runs the machine |
| `zernel machine check <name> [--json]` | Logs in and looks: the key exchange, Python, rsync, GPUs |
| `zernel machine set <name> --python <command or path>` | The Python runs there start with |

### `zernel exp list`

List all tracked experiments, the newest first, each with its tags.

```bash
zernel exp list
zernel exp list --limit 50
zernel exp list --tag baseline     # only the ones with this tag
```

Output:
```
ID                           Name                     Status      Loss   Acc    Duration
-----------------------------------------------------------------------------------------------
exp-20260330-142315-a1b2c3d4 llama3-finetune          Done      1.1870  0.8340 2h 14m
exp-20260330-120100-e5f6g7h8 llama3-baseline          Done      1.2341  0.8210 1h 42m
```

`--json` prints the same list for other programs to read. See
[JSON output](#json-output).

### `zernel exp show <id>`

Show full details of an experiment.

```bash
zernel exp show exp-20260330-142315-a1b2c3d4
zernel exp show exp-20260330-142315-a1b2c3d4 --json
zernel exp show exp-20260330-142315-a1b2c3d4 --json --points 500
```

It also shows the tags and the note of the run, what it used of the
machine, and the files it wrote.

With `--json` the answer also holds the metric history of the run. A long
run has more readings than a chart can use, so the history is thinned to
at most `--points` readings (2000 unless given), evenly spaced, always
with the first and the last. The looks at what the run used are thinned
the same way.

### `zernel exp note <id> [text]`, `zernel exp tag`, `zernel exp untag`

What you say about a run, kept apart from what `zernel run` observed.

```bash
zernel exp note exp-20260330-142315-a1b2c3d4 lr too high, loss jumps after epoch 12
zernel exp note exp-20260330-142315-a1b2c3d4            # show the note
zernel exp note exp-20260330-142315-a1b2c3d4 --clear    # take it away
zernel exp tag exp-20260330-142315-a1b2c3d4 baseline keep
zernel exp untag exp-20260330-142315-a1b2c3d4 keep
```

A note is up to 2000 characters. A tag is a short word: up to 32 letters,
digits, dots, dashes and underscores, starting with a letter or a digit,
and a run takes up to 16. Both are kept in `notes.json` in the folder of
the run, and go when the run is deleted.

### `zernel exp compare <a> <b>`

Diff hyperparameters and metrics between two experiments.

```bash
zernel exp compare exp-001 exp-002
```

Output:
```
Comparing: exp-001 vs exp-002
          llama3-baseline vs llama3-lr-sweep

Hyperparameters:
  learning_rate: 0.0001 -> 0.0003
  warmup_steps: 100 -> 200

Metrics:
  loss: 1.2341 -> 1.1870 (-3.8%)
  accuracy: 0.8210 -> 0.8340 (+1.6%)
```

### `zernel exp delete <id>`

Delete an experiment: its entry in the store and its folder, which holds
its log and its metric history. The script and its checkpoints are not
touched. An id that is not in the store is an error.

```bash
zernel exp delete exp-20260330-142315-a1b2c3d4
```

### `zernel exp fetch <id> <path>`

Bring a file that a run on a machine wrote there to the same place in the
folder the run was started from here (or under `--to <folder>`). Only paths
inside the run's folder are fetched.

```bash
zernel exp fetch exp-20261117-100000-abcd1234 models/model.pt
```

### `zernel model save <path>`

Keep a checkpoint, a file or a folder, under a name and a tag. The files
are copied to `~/.zernel/models/<name>/<tag>`.

```bash
zernel model save ./checkpoints/epoch-10 --name llama3-v1 --tag production
zernel model save models/starter.pt --name starter --tag v1 --run exp-20261112-024050-27430058
zernel model save models/starter.pt --name starter --tag v1 --no-sign
```

Saving under a name and tag that are taken puts the new files in the
place of the old ones. The old files and their signature are removed
once the new copy is complete.

With the files, `zernel` notes where the model came from, its origin:

- **The run that wrote it.** Without `--run`, this is the run that was
  started in a folder holding the checkpoint and was going when the
  checkpoint was last written. A file written after a run ended is not
  that run's, however soon after. Where no run fits, or more than one,
  none is named and the output says so: nothing is guessed, because the
  answer may be signed. `--run <id>` names the run yourself.
- **Of that run:** the script as it was named and its SHA-256 as it was
  when the run started, the git commit and whether tracked files had
  changes that were not committed, the settings, the last value of each
  metric, its state and its times. Not the folder it ran in: the origin
  is meant to be passed on, and a path would carry your user name.

`zernel run` writes the folder, the path of the script and its hash to
`context.json` in the folder of the run. Runs from before it did so are
never found, only named.

**Signing.** Where you have a key named `default`
(`zernel pqc keygen`), the model is signed as it is saved, with ML-DSA.
`--key <name>` signs with another key, and fails before anything is
saved when that key cannot be used. `--no-sign` saves without a
signature. The signature is the one `zernel pqc sign` makes
([Signatures](#signatures)), over every file of the model, with the
origin inside what is signed. Files and origin are bound together:
neither can be changed afterwards without `zernel model verify` saying
so.

### `zernel model sign <name:tag>`

Sign a model that was saved without a signature.

```bash
zernel model sign starter:v1
zernel model sign starter:v1 --key release
```

The origin that was noted when the model was saved goes inside what is
signed. It describes the files as they were saved, so a model whose
files have changed since is refused: save it again from files you trust.
A signature another key made is left alone unless `--replace` is given.

### `zernel model verify <name:tag>`

Check the signature of a saved model. Every file is read. It exits with
0 only for a valid signature over unchanged files.

```bash
zernel model verify starter:v1
zernel model verify starter:v1 --pub their.pub.pem   # against a public key file
zernel model verify starter:v1 --json
```

| Finding | `state` | Meaning |
|---|---|---|
| `VALID` | `valid` | These are the files a key you hold the public half of signed |
| `CHANGED` | `changed` | The signature is valid, and a file was changed, added or removed since. Each is listed |
| `NOT VALID` | `invalid` | The signature file is damaged, altered, or not made by the key it names |
| `UNKNOWN SIGNER` | `unknown_signer` | Signed by a key that is not in your key store. Nothing can be said until you have it (`zernel pqc import`) |
| `NOT SIGNED` | `unsigned` | There is no signature |
| `NOT CHECKED` | `unavailable` | The OpenSSL of this system has no ML-DSA (before 3.5) |

For `valid` and `changed`, the origin shown is the one the signature
covers. Otherwise it is the note made on this machine when the model was
saved, and is labelled as not signed.

What a valid signature shows is that these are the files, and this is
the account of their origin, that the holder of the key signed. It does
not show that the account is true: the origin is what the signer's
`zernel` wrote down. It does not show that the model is good or safe to
load.

### `zernel model list`

List the saved models, with the key each signature names. The list
checks no signature: `zernel model verify` does.

```bash
zernel model list
zernel model list --json
```

### JSON output

`zernel exp list --json`, `zernel exp show <id> --json` and
`zernel model list --json` print one JSON object on one line. Zernel ML
Studio reads these, and other programs may. `schema` is 1 today. It goes
up when a field is removed or changes meaning. Fields may be added without
it changing, so a reader should ignore the ones it does not know.

```json
{
  "schema": 1,
  "runs": [
    {
      "id": "exp-20261110-120000-abcd1234",
      "name": "train",
      "state": "done",
      "script": "train.py",
      "git_commit": "abc1234",
      "created_at": "2026-11-10T12:00:00Z",
      "finished_at": "2026-11-10T12:00:12Z",
      "duration_secs": 12.3,
      "metrics": { "loss": 0.2, "step": 5.0 },
      "hyperparams": { "lr": 0.01, "amp": true, "api-key": "(hidden)" }
    }
  ]
}
```

`state` is `running`, `done`, `failed`, `interrupted` or `queued`.
`metrics` holds the latest value of each metric. A metric whose latest
reading was NaN or infinite is left out: the history says when it
stopped being a number.

Each run also has `note` (or `null`), `tags` (a list, empty for none)
and `usage`: what the run used of the machine, or `null` for a run that
was not looked at.

```json
{
  "schema": 1,
  "samples": 41,
  "cpu_mean": 187.4,
  "cpu_peak": 240.0,
  "rss_peak_mib": 812.3,
  "gpu": { "count": 1, "util_mean": 93.0, "util_peak": 99.0, "mem_peak_mib": 10240.0, "run_mem_peak_mib": 9800.0 }
}
```

`samples` is the number of looks the figures are from. `cpu_mean` and
`cpu_peak` are in percent of one processor core. `gpu` is `null` where no
NVIDIA GPU was seen. In it, `util_mean` is over all GPUs and over the
run, `mem_peak_mib` is the most GPU memory seen in use on the machine,
and `run_mem_peak_mib` the most the processes of the run held. A figure
that could not be read is `null`.

`exp show --json` gives one such run as `run`, and with it:

| Field | Meaning |
|---|---|
| `log_path` | The file holding what the script printed, or `null` |
| `series_total` | The number of readings in the history of the run |
| `series` | The history, thinned to `--points`: `{"t": 12.4, "values": {"loss": 1.93, "step": 40.0}}`, where `t` is seconds since the run started. A reading that was NaN or infinite is named in `not_numbers` instead: `{"t": 40.2, "values": {"step": 120.0}, "not_numbers": ["loss"]}`. Without one, `not_numbers` is left out |
| `cwd` | The folder the run was started in, or `null` for a run from before it was noted |
| `script_sha256` | SHA-256 of the script as it was when the run started, or `null` |
| `outputs` | The files the run wrote: `{"truncated": false, "files": [{"path": "models/starter.pt", "size_bytes": 5632, "written_at": "2026-11-12T05:21:26Z", "checkpoint": true}]}`. `path` is from `cwd`. `null` for a run that is still going or from before lists were made |
| `usage_series` | The looks at what the run used, thinned to `--points`: `{"t": 4.0, "cpu": 187.5, "rss_mib": 812.3, "gpus": [{"index": 0, "util": 93.0, "mem_mib": 10240.0, "mem_total_mib": 24564.0}], "gpu_mem_run_mib": 9800.0}`. What a look could not read is left out of it |

`model list --json` gives `models`, each with `name`, `tag`, `version`,
`size_bytes`, `saved_at`, `git_commit`, `source_path`, `path` (the
folder the checkpoint was copied to), `origin` (see below, or `null` for
a model saved before origins were noted) and `signature`. `signature` is
`null` for a model without one, and otherwise says who the signature
names, unchecked: `algorithm`, `key_id`, `key_name` (the name of that
key in your key store, or `null`) and `own_key`. Beside `models`,
`signing` says whether this system can sign (`available`) and with which
keys of your own (`keys`).

An origin:

```json
{
  "tool": "zernel 0.1.0",
  "model": "starter:v1",
  "saved_at": "2026-11-12T02:41:10Z",
  "run": {
    "id": "exp-20261112-024050-27430058",
    "name": "train",
    "link": "found",
    "state": "Done",
    "started_at": "2026-11-12T02:40:50Z",
    "finished_at": "2026-11-12T02:41:03Z",
    "duration_secs": 12.6,
    "script": "train.py",
    "script_sha256": "702739f2...",
    "git_commit": "abc1234",
    "git_dirty": false,
    "settings": { "epochs": 30, "lr": 0.02 },
    "metrics": { "accuracy": 0.912, "loss": 0.1707 }
  }
}
```

`run` is left out when no run is named. `link` is `found` when `zernel`
tied the run to the model itself, and `named` when `--run` did.

`model verify --json` gives `model`, `path`, `state` (the table under
`zernel model verify`), `message` (the finding in a sentence),
`problems` (for `changed`: what differs), `signature` (as in the list,
and for a signature that was checked also `signed_at` and `files`),
`origin`, `origin_signed` (true when the origin is the one the signature
covers) and `run_known_here` (whether the run the origin names is among
the runs recorded on this machine, or `null` when it names none). The
exit code is 1 for every state but `valid`, and the JSON is printed all
the same.

### `zernel mcp`

A tool server for assistants: it lets a language model look at what
zernel recorded on this machine, and change nothing. It speaks the Model
Context Protocol (MCP) on standard input and output, the way most
assistants start a tool server: they run a command and talk to it.

```bash
zernel mcp                               # Data files in the folder it is started in
zernel mcp --root ~/projects/a --root ~/data
zernel mcp --no-data                     # Runs and models only
```

The tools:

| Tool | What it gives |
|---|---|
| `list_runs` | The runs, newest first: id, name, state, when, how long, settings and last results, with a metric whose last reading was not a number named so. Takes `limit`, `tag`, `state`, and `order_by` (a result or a setting, lowest first, or highest first with `highest_first`; runs without it come last) |
| `get_run` | One run: script and its SHA-256, git commit, settings, last results, what stands out (a failed or interrupted run, a metric that stopped being a number, a loss that grew instead of falling, an accuracy that stayed 0), how each metric went (first, last, lowest and highest with when, a dozen readings across the run, and when it stopped being a number), what it used of the machine, the files it wrote, note and tags, and the last 25 lines of its log |
| `get_metric_history` | The readings of one metric of a run, thinned to `points` (50, at most 200) |
| `compare_runs` | 2 to 8 runs: the settings that differ, the ones they share, and their last results side by side |
| `list_models` | The saved models with the run each came from and the key its signature names, unchecked |
| `check_model` | What `zernel model verify` finds for a model |
| `list_datasets` | The `.csv`, `.tsv`, `.jsonl`, `.ndjson` and `.parquet` files in the folders it was given |
| `summarise_dataset` | What `zernel data profile` says of a data file, and the share of each value in columns with 20 values or fewer |
| `get_dataset_rows` | Rows of a data file, at most 50 at a time |

A run is named by its id, or by the last part of it (`3a2a42a2`) when only
one run has that. Every answer is text written for a model, at most 12,000
characters, and says so where it was cut. A tool that cannot do what it was
asked answers in words with what to do instead, marked as an error, so that
the model can try again.

What it does not do:

- Nothing is changed, run, signed or deleted. Every tool says so to the
  client (`readOnlyHint`). A model that is told something false, by a
  line of a log or a row of data it reads, can be misled, but it cannot act
  on it through these tools.
- Data files are read only inside the folders given with `--root`, or
  the folder it is started in. A path out of them, by `..` or otherwise,
  is refused. Runs and saved models are those of the user it runs as.
- No resources and no prompts, only tools. It asks the client for nothing.

It answers versions 2025-11-25, 2025-06-18, 2025-03-26 and 2024-11-05 of
the protocol. It was tried with ML Studio's own chat, with the official
MCP Python SDK (version 2.3.0), and by hand. Other assistants were not
tried: one that starts a tool server by command takes `zernel` as the
command and `mcp` (with `--root <folder>` if wanted) as its arguments.
Standard output carries the protocol only; zernel's own messages go to
standard error.

### `zernel model deploy <name:tag>`

Deploy a model for inference.

```bash
zernel model deploy llama3-v1:production --port 8080
```

### `zernel job submit <script>`

Submit a distributed training job.

```bash
zernel job submit train.py --gpus-per-node 8 --nodes 4 --framework pytorch --backend nccl
```

### `zernel doctor`

Diagnose the Zernel environment.

```bash
zernel doctor
```

Checks: the operating system, which Python Zernel starts and where it
comes from (see [ML tools](#ml-tools-zernel-install)), the NVIDIA driver,
the CUDA toolkit, PyTorch and whether it can use a GPU, whether an Ollama
answers on this machine, Git, `zerneld`, and the experiment database.

A machine without an NVIDIA GPU is not a fault: the GPU checks are then
skipped, and PyTorch on the processor passes.

### `zernel query "<ZQL>"`

Query experiments with ZQL (Zernel Query Language).

```bash
zernel query "SELECT name, loss, learning_rate FROM experiments WHERE loss < 1.5 ORDER BY loss ASC LIMIT 10"
```

## ZQL Syntax

ZQL is a SQL-like query language for the experiment store.

```sql
SELECT <columns>
FROM <table>
[WHERE <condition> [AND <condition>...]]
[ORDER BY <column> [ASC|DESC]]
[LIMIT <n>]
```

**Available tables:** `experiments`

**Available columns:** `id`, `name`, `status`, `loss`, `accuracy`, `learning_rate`, and any metric extracted during training.

**Operators:** `=`, `!=`, `<`, `>`, `<=`, `>=`

**Examples:**
```sql
-- All experiments sorted by loss
SELECT * FROM experiments ORDER BY loss ASC

-- Experiments better than baseline
SELECT name, loss FROM experiments WHERE loss < 1.5

-- Failed experiments
SELECT name, status FROM experiments WHERE status = 'Failed'
```

## Data Storage

All data is stored locally in `~/.zernel/`:

```
~/.zernel/
  experiments/
    experiments.db          # SQLite database
    <experiment-id>/
      output.log            # What the script printed
      metrics.jsonl         # Every metric reading, one per line
      run.json              # Only while the run is going: its process
  models/
    registry.json           # Model registry index
    <model-name>/
      <tag>/                # Checkpoint files
  ml-env/                   # The Zernel ML environment (zernel install)
  tools/
    ollama/                 # The Ollama that zernel install fetched
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `ZERNEL_LOG` | `zernel=warn` | Log level filter |
| `ZERNEL_PYTHON` | not set | The Python interpreter every command starts, in place of the Zernel ML environment |
| `ZERNEL_ML_ENV` | `~/.zernel/ml-env` | Where the Zernel ML environment is kept |
| `ZERNEL_TOOLS_DIR` | `~/.zernel/tools` | Where tools that are not Python are kept |

## Configuration

Project-level configuration lives in `zernel.toml`:

```toml
[project]
name = "my-project"
version = "0.1.0"

[training]
framework = "pytorch"
gpus = "auto"

[tracking]
enabled = true
auto_log = true
```

---

## GPU Management (`zernel gpu`)

```bash
zernel gpu status              # Clean overview (nvidia-smi replacement)
zernel gpu top                 # Real-time GPU process viewer
zernel gpu mem                 # Memory usage by process
zernel gpu kill 0              # Kill all processes on GPU 0
zernel gpu lock 0,1 --for-job job-123   # Reserve GPUs
zernel gpu unlock 0,1          # Release reservation
zernel gpu temp --alert 85     # Temperature monitoring with alerts
zernel gpu power --limit 300W  # Set power limit
zernel gpu health              # ECC errors, throttling, PCIe check
```

## ML Benchmarks (`zernel bench`)

```bash
zernel bench all               # Four tests, about five seconds each
zernel bench quick             # The same four, about one second each
zernel bench gpu               # Matrix multiply at four sizes (needs an NVIDIA GPU)
zernel bench dataloader --workers 8          # DataLoader throughput, samples held in memory
zernel bench dataloader ./data --workers 8   # The files of a folder read through a DataLoader
zernel bench memory            # Time to get GPU memory from the driver (needs an NVIDIA GPU)
zernel bench e2e --model resnet50 --iterations 100 --batch 32   # Training steps of a torchvision model
zernel bench report            # Not built: says how to save the output of bench all
```

The tests need PyTorch (`zernel install pytorch`). They run on the GPU
when PyTorch finds one and on the processor otherwise, and the first line
of the output names the device. Every figure is measured there and then.
Nothing is compared with another machine, and no gain is stated.

`bench all` and `bench quick` multiply two matrices (4096 x 4096 on a GPU,
1024 x 1024 on a processor), copy a 256 MB tensor, pass 4,096 samples held
in memory through a DataLoader with 0 and with 4 workers, and time
training steps of one layer of 4096 x 4096.

`bench dataloader` times one pass for 0, 1, 2 and 4 workers and for the
number given with `--workers`. With a folder it reads every file under it
whole, without decoding, and reports files and megabytes per second.

`bench e2e` times training steps of a model torchvision knows, with
untrained weights and made-up images.

`bench gpu` and `bench memory` say that they need an NVIDIA GPU, and fail,
on a machine without one. Neither they nor the GPU side of the other tests
has been run on a GPU yet.

## ML Debugger (`zernel debug`)

```bash
zernel debug why-slow          # 4-step diagnosis: GPU util, CPU, memory, recommendations
zernel debug oom               # Free and used memory of every GPU (needs an NVIDIA GPU)
zernel debug nan train.py --lr 0.1   # Run with PyTorch's anomaly detection, which names the operation behind a NaN
zernel debug hang              # NCCL deadlock diagnosis (env var configuration)
zernel debug checkpoint ./ckpt.pt    # What a checkpoint holds: entries, shapes, kinds, size, NaN values
zernel debug trace train.py    # Run with CUDA_LAUNCH_BLOCKING=1 + stack traces
```

`debug oom`, `debug nan` and `debug checkpoint` need PyTorch
(`zernel install pytorch`).

`debug checkpoint` reads tensors and plain values only (PyTorch's
`weights_only`). A file that holds anything else is refused: loading it in
full would run code from the file.

`debug oom` reports memory as the driver sees it, for all programs
together. It has not been run on a GPU yet.

## Training Profiler (`zernel profile`)

```bash
zernel profile run train.py --epochs 1   # The whole script under PyTorch's profiler
zernel profile run train.py --trace ./train.trace.json   # Choose where the trace goes
zernel profile timeline --duration 30    # GPU use once a second, from nvidia-smi
zernel profile cuda train.py             # Hand the script to NVIDIA Nsight Systems (nsys)
```

`profile run` runs the script from start to end with `torch.profiler`,
with the arguments that follow its name, so give it a short run. It prints
the 20 operations that took the most time, by time on the GPU when PyTorch
finds one and on the processor otherwise, and saves a trace under
`~/.zernel/profiles` that https://ui.perfetto.dev opens. A script that
ends with an error still gets the profile of the part that ran, and the
command fails.

`profile cuda` only starts `nsys`, and says so when it is not installed.

## Dataset Management (`zernel data`)

```bash
zernel data profile ./reviews.csv      # Columns, kinds, missing values, copies of rows
zernel data profile ./reviews.csv --json   # The same for other programs
zernel data profile ./train.parquet    # Parquet files too
zernel data profile ./images/          # Dir: file count, extensions, total size
zernel data rows ./train.parquet --from 5000 --count 100   # The rows themselves, a page at a time
zernel data split ./reviews.csv --train 0.8 --val 0.1 --seed 42   # New train, val and test files
zernel data shard ./reviews.csv --shards 8   # New files of equal size
zernel data cache ./data --to /nvme/cache   # rsync to fast storage
zernel data benchmark ./data --threads 4    # How fast the files under a path can be read
zernel data serve ./data --port 8888   # HTTP file server, this machine only
zernel data serve ./data --listen 0.0.0.0   # to other machines (no sign-in; allow the port in the firewall)
```

### `zernel data split <file>` and `zernel data shard <file>`

Both work on one `.csv`, `.tsv`, `.jsonl` or `.ndjson` file and write new
files. The file itself is only read: it is not changed, moved or renamed.
A folder is refused.

```
$ zernel data split reviews.csv
Split reviews.csv: 1,000 rows, seed 42
  train  800 rows  reviews.train.csv
  val    100 rows  reviews.val.csv
  test   100 rows  reviews.test.csv
reviews.csv itself was not changed.
```

| | |
|---|---|
| Parts of a split | `--train` and `--val` are shares of the rows. What is left is the test part. With nothing left, there is no test file |
| Which row goes where | Decided by `--seed` and the number of rows. The same seed on the same file gives the same split |
| Shards | `--shards N`, at most 512, equal in size give or take one row. Rows are dealt out in turn, or with `--seed` in an order that depends on the seed |
| Names | `reviews.train.csv`, `reviews.val.csv`, `reviews.test.csv`, `reviews.shard-0000.csv`, beside the file or in the folder given with `--out` |
| Existing files | Not replaced. The command stops before it writes anything, unless `--force` is given |
| Header | The first line of a CSV or TSV file is repeated at the top of every part, unless `--no-header` |
| Rows | Copied byte for byte, in the order they have in the file. A quoted field with a line break in it stays whole |

Rows are not grouped by label first: a split is not stratified.

### `zernel data benchmark <path>`

Reads every file under the path once, from start to end, with `--threads`
readers at a time, and reports megabytes and files per second. Nothing is
decoded: this is the speed of the storage. A file read a moment ago comes
from memory, so the first run after the machine starts is the one that
shows the disk.

### `zernel data profile <file>`

Reads a `.csv`, `.tsv`, `.jsonl`, `.ndjson` or `.parquet` file from start
to end, one row at a time, and summarises it. The file is not loaded into
memory and is not changed.

```
Dataset: data/reviews.csv
  CSV, 120,294 bytes, 2,400 rows, 7 columns

  Column           Kind       Missing  Distinct  Values
  id               integer          0     2,300  1 to 2300, mean 1152.7325
  text             text           152     1,516  ...
  stars            integer          0         4  1 to 5, mean 4.1092
  age              mixed            0        54  18 to 70, mean 43.8663
  language         text             0         1  en (2,400)
  label            text             0         3  positive (2,085), negative (277), spam (38)

  Labels appear to be in "label".

  Worth a look:
    100 rows are an exact copy of an earlier row (4.2%).
    Column "text" has no value in 152 of 2,400 rows (6.3%).
    Column "age" holds values of more than one kind, such as numbers and text.
    Column "language" has the same value in every row that has one.
    The classes in "label" are far from balanced: "positive" has 2,085 rows and "spam" has 38 rows.
```

What it works out, and how:

| | |
|---|---|
| Separator | The tab for `.tsv`. Otherwise whichever of `,` `;` tab `\|` appears most in the first line, outside quotes |
| Header | The first line, unless `--no-header`. An empty name becomes `column 3`, a repeated one `name (2)` |
| Missing | An empty value, and `NA`, `N/A`, `NaN`, `null`, `None` in any case. In JSON Lines also a key the row does not have |
| Kind | `integer`, `number`, `boolean`, `text`, `nested` (lists and objects in JSON Lines and Parquet), `mixed` or `empty`. A Parquet file says what each column holds, and that is taken as it is: see below |
| Different values | Counted exactly up to 10,000 per column. Past that the count is "10,000 or more" and no most frequent values are given |
| Copies of rows | Rows identical to an earlier one, up to 5,000,000 rows. Past that they are not counted, and the summary says so |
| Labels | A column named `label`, `labels`, `target`, `class`, `category`, `y`, `sentiment` or `intent` with 2 to 100 different values |
| Rows shown | The first 50, or `--rows N` |

The columns of a JSON Lines file are listed by name, not in the order the
file has them.

**Parquet files** are read with the `parquet` crate of the Apache Arrow
project, which reads files compressed with Snappy, Zstandard, gzip, LZ4
or Brotli. Encrypted files are not read. Files written by pyarrow, pandas
and polars, in both versions of the format and with groups of rows of any
size, have been tried. What a value is:

| In the file | Kind | Shown as |
|---|---|---|
| Whole numbers of any width, signed or not | `integer` | The number |
| Floating point and decimal numbers | `number` | The number. A NaN counts as missing: the usual writers mark a missing number so |
| Booleans | `boolean` | `true`, `false` |
| Strings, and dictionary-encoded ones (pandas categories) | `text` | The string |
| Dates and times | `text` | `2026-01-01`, `2026-01-01 00:00:00.000`. A timestamp the file marks as UTC ends in `+00:00`. One it does not, as pyarrow and pandas write a timestamp without a time zone, is shown without one |
| Bytes that are not text | `text` | `(3 bytes: c1 c1 c1)`. A longer value is cut after 16 bytes, with a digest of all of them, so that values that begin alike still count as different |
| Lists, maps and structs | `nested` | `["x", "y"]`, `{a: 1, b: [1, 2]}` |

`--no-header` means nothing for a Parquet file: its columns have names.
`zernel data split` and `shard` do not take Parquet files: they write new
files in the format they read.

### `zernel data rows <file>`

Gives the rows of a data file as they are, a page at a time: what a grid
shows. Nothing is changed.

```bash
zernel data rows train.parquet                         # The first 100 rows
zernel data rows train.parquet --from 5000 --count 50  # Rows 5,001 to 5,050
zernel data rows reviews.csv --json
```

`--from` is counted from 0. `--count` is 100 unless given, and 1,000 at
most. The text output is one line of column names, the rows with a tab
between the values, and a line that says which rows these are.

A Parquet file is entered at the group of rows the page starts in, so a
page far down a large file comes as fast as the first. A CSV, TSV or JSON
Lines file has no such way in: it is read from its first line up to the
page. Tried with 5,000,000 rows: the last page took 0.3 s in a Parquet
file and 0.6 s in the same rows as an 87 MB CSV file, on a build of
zernel made for debugging.

`--json` prints one object with `schema` 1: `path`, `format`, `columns`,
`from`, `rows` (a list for each row, one value for each column: the value
as text, or `null` where the row has none; a value longer than 400
characters is cut and ends in `...`), `total` (the rows of the file, or
`null` where that is not known without reading on: a CSV, TSV or JSON
Lines page that did not reach the end of the file) and `more` (whether
rows follow).

`--json` prints one JSON object with `schema` 1: `path`, `format`,
`size_bytes`, `rows`, `duplicate_rows` (`null` when not counted),
`label_column`, `columns` (each with `name`, `kind`, `missing`, `distinct`,
`distinct_capped`, `min`, `max`, `mean`, `std_dev`, `min_length`,
`max_length` and `top`, the most frequent values with their counts),
`findings` (each with `kind`, `column` and `message`) and `preview.rows`.

## Inference Server (`zernel serve`)

```bash
zernel serve start ./model             # Auto-detect engine (vLLM/TRT/ONNX)
zernel serve start ./model --engine vllm --replicas 4   # Tensor-parallel
zernel serve start ./model --quantize int8              # Quantized inference
zernel serve list                      # Show running inference servers
zernel serve stop my-model             # Stop server
zernel serve benchmark http://localhost:8080 --requests 50 --concurrency 4   # Time chat requests
```

`serve benchmark` sends chat requests (`POST /v1/chat/completions`) to a
server that speaks the OpenAI API, such as Ollama, vLLM or llama.cpp. It
asks the model named with `--model`, or the first one the server lists,
the question given with `--prompt`, `--requests` times, `--concurrency` at
a time, and reports how many succeeded, the median and the 95th percentile
of the time to a whole reply, and requests per second. Tokens per second
are given only when every reply says how many tokens it holds. A server
that does not answer is an error, and so is a run in which no request
succeeded. A key, where the server wants one, is read from
`ZERNEL_SERVE_API_KEY`. It has been run against a test server, not against
a model.

## Model Hub (`zernel hub`)

```bash
zernel hub push ./model --name org/llama-finetune --tag v1  # Push to local hub
zernel hub pull org/llama-finetune:v1                       # Pull from hub
zernel hub list                        # List all hub entries
zernel hub search "llama"              # Search by name
```

## Cluster Management (`zernel cluster`)

```bash
zernel cluster add gpu-server-01 --gpus 8 --user root  # Register node (SSH test)
zernel cluster status                  # Live overview: all nodes, GPU util, memory
zernel cluster ssh gpu-server-01       # SSH to a node
zernel cluster sync ./code --to ~/     # rsync to all nodes
zernel cluster run "nvidia-smi" --on all  # Run command on all nodes
zernel cluster drain gpu-server-01     # Mark for maintenance
```

## GPU Cost Tracking (`zernel cost`)

```bash
zernel cost summary                    # Total jobs, GPU-hours, success rate
zernel cost job job-123                # Cost for a specific job
zernel cost budget --set 10000         # Set GPU-hour budget with alerts
zernel cost report --month march       # Generate cost report
```

## Environment Management (`zernel env`)

```bash
zernel env show                        # Display current environment
zernel env snapshot --output env.yml   # Save to file
zernel env diff env-a.yml env-b.yml    # Compare two environments
zernel env reproduce env.yml           # Recreate from snapshot
zernel env export --format docker      # Generate Dockerfile
zernel env export --format pip         # Generate requirements.txt
```

## Notebook Management (`zernel notebook`)

```bash
zernel notebook start --port 8888      # Launch Jupyter Lab
zernel notebook open train.ipynb       # Open specific notebook
zernel notebook convert train.ipynb --to py   # Convert to Python script
zernel notebook list                   # List running servers
zernel notebook stop                   # Stop all servers
```

## ML tools (`zernel install`)

No ML tools come with the image. `zernel install` adds them for the user
who runs it. It needs no administrator rights and does not change the
Python of the system.

```bash
zernel install --list              # the tools, and which are installed
zernel install pytorch             # one tool
zernel install transformers jax    # several
zernel install pip einops          # any other Python package
zernel install ollama              # a model server on this machine
zernel install --remove ollama     # take a tool out again
```

| Tool | What is installed |
|---|---|
| `pytorch` | PyTorch with torchvision and torchaudio |
| `jax` | JAX |
| `tensorflow` | TensorFlow |
| `transformers` | Hugging Face Transformers, Datasets and Accelerate |
| `peft` | PEFT and TRL |
| `sklearn` | scikit-learn |
| `pandas` | pandas, Polars and PyArrow |
| `matplotlib` | Matplotlib, seaborn and Plotly |
| `jupyter` | JupyterLab and its widgets |
| `tensorboard`, `mlflow`, `wandb`, `gradio`, `chromadb` | The package of that name |
| `langchain` | LangChain with its community integrations |
| `faiss` | FAISS |
| `llamacpp` | llama.cpp for Python, with its model server. It is compiled on the machine, which takes a few minutes |
| `vllm` | vLLM. Only of use with an NVIDIA GPU |
| `ollama` | The Ollama model server, see below |

### The Zernel ML environment

Python tools go into one Python environment of the user,
`~/.zernel/ml-env`, which the first install creates. The environment sees
the Python packages of the system (NumPy, Matplotlib, the notebook
kernel), so those are not fetched a second time.

Every `zernel` command that starts Python starts it from that
environment, with the environment's programs first on the path:
`zernel run train.py` finds the PyTorch that `zernel install pytorch`
installed, and `zernel notebook` finds the JupyterLab of
`zernel install jupyter`. Zernel ML Studio runs Python files and
notebooks with it too. In a terminal, activate it with
`source ~/.zernel/ml-env/bin/activate`.

Which Python is used, in this order:

1. The one named in `ZERNEL_PYTHON`.
2. An environment you activated yourself (`VIRTUAL_ENV` or
   `CONDA_PREFIX` is set). `zernel install` then installs into it.
3. The Zernel ML environment, once it exists.
4. The Python of the system.

`zernel doctor` says which one it is.

### Builds for the processor and for NVIDIA GPUs

PyTorch, JAX, TensorFlow and FAISS each come in a build that runs on the
processor and a much larger one that uses an NVIDIA GPU through CUDA.
`zernel install` takes the GPU build when the NVIDIA driver reports a GPU
(`nvidia-smi` lists one) and the processor build otherwise, and says
which it took and why. `--build cpu` and `--build cuda` decide it by
hand. A machine that has an NVIDIA GPU but no driver gets the processor
build and is told how to change that later.

Tools that build on PyTorch (`transformers`, `peft`, `vllm`) install
PyTorch first, in the same build, so that pip does not fetch a different
one as a dependency. `vllm` is refused on a machine without an NVIDIA GPU
unless `--build cuda` is given.

After an install the tool is imported once. One that was installed but
does not import is reported as a failure.

### Ollama

`zernel install ollama` fetches release 0.40.16 from the Ollama project
(about 1.5 GB to download) and checks it against the SHA-256 named in
`zernel-cli/src/commands/install.rs`. A download that does not match is
thrown away. The archive is unpacked as it arrives and is not kept. On a
machine without an NVIDIA GPU the CUDA libraries, most of the archive,
are left out, and the result is a little over 100 MB.

| What | Where |
|---|---|
| The program | `~/.zernel/tools/ollama`, linked as `~/.local/bin/ollama` |
| The service | `zernel-ollama.service` of the user (`systemctl --user`). It starts at sign-in and listens on 127.0.0.1:11434 only |
| The models | `~/.ollama`, fetched with `ollama pull <model>`. None comes with it |

`zernel install --remove ollama` stops and removes the service and the
program, and leaves the models. An Ollama that was installed some other
way is left alone, by the install and by the removal.

### `zernel install --list --json`

One JSON object on one line, for programs:

```json
{
  "schema": 1,
  "environment": {
    "path": "/home/ada/.zernel/ml-env",
    "exists": true,
    "python": "/home/ada/.zernel/ml-env/bin/python",
    "python_version": "3.13.5",
    "source": "zernel"
  },
  "nvidia_gpu": "none",
  "tools": [
    { "name": "pytorch", "summary": "PyTorch with torchvision and torchaudio", "kind": "python", "installed": true, "version": "2.15.0+cpu", "needs_nvidia_gpu": false },
    { "name": "ollama", "summary": "Ollama model server, run for this user", "kind": "server", "installed": true, "version": "0.40.16", "running": true, "needs_nvidia_gpu": false }
  ]
}
```

`source` is `named`, `activated`, `zernel` or `system`, as in the order
above. `nvidia_gpu` is `working`, `no_driver` or `none`. `running` is
there for servers only.

### What was tried

On the desktop image, in a virtual machine and in a copy of its file
system, without a GPU: every tool of the table except `vllm` was
installed into one environment and imported, PyTorch, JAX and TensorFlow
each ran a small computation, and `zernel run` and a notebook used the
environment. `zernel install ollama` was run in the live session, a small
model was fetched and answered, in a terminal and in Zernel ML Studio,
and the removal was run.

Not tried: anything on a machine with an NVIDIA GPU. The GPU builds were
installed and imported on a machine without one, which shows that they
install on this Python and nothing more.

## Post-Quantum Signatures and Encryption (`zernel pqc`)

Signs and encrypts model files with the post-quantum algorithms NIST standardized in 2024.

```bash
zernel pqc status                       # Which algorithms this system provides, and the key store
zernel pqc keygen --name mykey          # New keys: ML-DSA for signing, ML-KEM and X25519 for encryption
zernel pqc keygen --name top --level 5  # The stronger parameter sets
zernel pqc sign ./model --key mykey     # Sign a file or a whole folder
zernel pqc verify ./model               # Check it. Exits non-zero unless everything is as signed
zernel pqc verify ./model --pub their.pub.pem   # Check against a public key file
zernel pqc encrypt weights.bin --key mykey      # Encrypt a file to a key
zernel pqc encrypt weights.bin --pub their.pub.pem
zernel pqc decrypt weights.bin.zernel-enc --key mykey
zernel pqc keys                         # List keys
zernel pqc import their.pub.pem --name partner  # Keep somebody's public keys
zernel pqc boot-status                  # Firmware and Secure Boot state. It verifies nothing
```

### Algorithms

| | Level 3 (default) | Level 5 |
|---|---|---|
| Signature | ML-DSA-65 (FIPS 204) | ML-DSA-87 |
| Key agreement | ML-KEM-768 (FIPS 203) together with X25519 | ML-KEM-1024 together with X25519 |
| Key derivation | HKDF-SHA-256 | HKDF-SHA-512 |
| File cipher | AES-256-GCM | AES-256-GCM |
| File hashes | SHA-256 | SHA-512 |

Level 5 uses the ML-KEM, ML-DSA, AES and SHA parameter sets that CNSA 2.0 names. X25519 is used beside ML-KEM at both levels, so that a flaw found in one of the two does not expose a file.

All of it is done by the system's OpenSSL, which must be version 3.5 or later. Zernel ships 3.5. On a system with an older OpenSSL, `zernel pqc status` says so and the other commands refuse to run.

### Keys

`zernel pqc keygen --name NAME` writes two files to `~/.zernel/pqc` (or to `ZERNEL_PQC_DIR`):

- `NAME.key.pem`: the private keys, readable by you only. Back it up: there is no other copy and no way to recover it.
- `NAME.pub.pem`: the public keys. Give this file to anyone who checks your signatures or encrypts files for you.

Both are standard PEM files that `openssl pkey` can read. The private key file is not protected by a passphrase: keep it on an encrypted disk.

### Signatures

`zernel pqc sign PATH` writes `PATH.zernel-sig`. For a folder, one signature covers every file in it: a changed file, a missing file and a file added later all make `verify` fail.

`zernel pqc verify PATH` succeeds only if the signature was made by a key you trust: one in your key store, or the one you pass with `--pub`. A signature only says who signed. Check a public key's id with its owner before you rely on it.

A signature can be checked without Zernel:

```bash
jq -r .manifest model.zernel-sig | base64 -d > manifest.json
jq -r .signature model.zernel-sig | base64 -d > manifest.sig
openssl pkeyutl -verify -pubin -inkey their.pub.pem -in manifest.json -sigfile manifest.sig
jq -r '.entries[] | .hash + "  model/" + .path' manifest.json | sha256sum -c -
```

The signature of a saved model (`zernel model save`, `zernel model sign`) is the same file with one more field in the manifest: `origin`, the account of where the model came from. It is inside what is signed, and `jq .origin manifest.json` shows it. A manifest without it is a plain file or folder. Versions of Zernel from before origins skip the field and check the files as before.

### Encryption

`zernel pqc encrypt FILE` writes `FILE.zernel-enc` and leaves the original in place. `--remove` deletes it afterwards, with an ordinary delete. Only single files are encrypted: pack a folder with `tar` first.

Decryption fails, and writes nothing, if the key is wrong or a single bit of the file has changed, including a file that was cut short.

### Limits

- The algorithms are standard. The encrypted file format, and the way ML-KEM and X25519 are combined in it, are Zernel's own and have had no outside review.
- Nothing here is FIPS validated.
- Private keys are stored without a passphrase.
- The signing time in a signature is what the signer's clock said. Nothing proves it.
- There is no post-quantum boot chain, and Zernel does not support Secure Boot.
- Files from Zernel 0.1.0: `.zernel-enc` files still decrypt with the key they were made with. `.zernel-sig` files from that version were keyed checksums, not signatures, and must be made again.

[pqc-audit.md](pqc-audit.md) records what earlier versions did and claimed.

### Readiness: scan and fix

The same command looks at the cryptography of the whole machine: which parts a quantum computer could break, and what can be done about each today.

```bash
zernel pqc scan                         # Look at this machine now and print the report
zernel pqc report                       # The newest report, without scanning again
zernel pqc inventory                    # Every key and certificate the scan found
zernel pqc fixes                        # The fixes Zernel has: what each changes, what may stop working
sudo zernel pqc fix ssh-server-pq-kex   # Apply one. It asks first; --yes skips the question
sudo zernel pqc revert ssh-server-pq-kex   # Take it out again
zernel pqc history                      # Past scores, and every fix applied or taken out
zernel pqc sign-models                  # Sign every saved model that has no signature
zernel pqc sign-models --remove         # Take away the signatures your key made
```

`scan`, `report`, `inventory`, `fixes` and `history` take `--json`.

The work is done by the service `zernel-pqcd`. The person at the machine may read the report. Over SSH, and for every fix, an administrator is needed: use `sudo`. Where the service is not running, `scan` scans directly with your own rights and says so, and root can still apply or take out a fix.

[pqc-readiness.md](pqc-readiness.md) says what is checked, how the score is worked out, what each fix writes, and what the scan does not see.

## Smart GPU Power Management (`zernel power`)

Phase-aware GPU power management that reduces energy 10-20% with <1% throughput impact.

```bash
zernel power status            # Show GPU power state (clocks, draw, limit, efficiency)
zernel power enable            # Enable phase-aware power management
zernel power disable           # Reset GPUs to default power state
zernel power energy            # Show energy consumption for training
zernel power carbon            # Carbon footprint estimate (kWh to CO2)
zernel power carbon --intensity 0.25   # Custom grid intensity (kg CO2/kWh)
zernel power profile train.py  # Profile GPU power during a script
```

## Training Optimization (`zernel optimize`)

```bash
zernel optimize precision train.py     # Mixed precision advisor (BF16/FP16/TF32)
zernel optimize memory                 # CUDA memory allocator configuration
zernel optimize checkpoint ./ckpt      # Checkpoint optimization recommendations
zernel optimize scan train.py          # Full optimization audit
zernel optimize numa                   # NUMA topology + data placement advice
```

## GPU Fleet Management (`zernel fleet`)

Enterprise-scale GPU fleet management for 100-10,000+ GPUs.

```bash
zernel fleet status            # Fleet-wide GPU utilization, power draw, daily cost
zernel fleet costs             # Cost attribution by period
                               #   A100 on-demand: $2.50/GPU-hr
                               #   A100 reserved:  $1.50/GPU-hr
                               #   H100 on-demand: $4.00/GPU-hr
                               #   On-prem (electricity): $0.10/kWh
zernel fleet idle              # Detect GPUs below utilization threshold
zernel fleet idle --threshold 5 --duration 30  # Custom thresholds
zernel fleet reclaim           # Power down idle GPUs
zernel fleet reclaim --dry-run # Preview what would be reclaimed
zernel fleet rightsize         # GPU type recommendations from usage patterns
zernel fleet plan --growth 15  # 12-month capacity forecast
zernel fleet health            # Check all fleet subsystems
```

## Audit Trail (`zernel audit`)

What Zernel recorded about experiments and models, for you or an auditor to read.

```bash
zernel audit trail <exp-id>    # One experiment, and whether the signature of its log is valid
zernel audit export --format json   # Export the experiment history
zernel audit export --format csv    # The same, for spreadsheets
zernel audit lineage model:tag      # What the model registry recorded about a model
zernel audit provenance <id>        # Lists what a provenance record is made of. It checks nothing yet
zernel audit report                 # Lists the evidence Zernel can give an auditor
```

Zernel collects evidence. It does not produce SOC 2, HIPAA, ISO 27001 or GDPR reports: whether a standard is met is for an auditor to decide. The experiment history is an ordinary SQLite file. To make a record tamper-evident, sign it with `zernel pqc sign`.

## Developer Onboarding (`zernel onboard`)

Gets a new team member from "laptop" to "training a model" in minutes.

```bash
zernel onboard setup my-project    # 5-step automated onboarding:
                                   #   1. Environment check (python, git, GPU)
                                   #   2. ML stack verification
                                   #   3. Project creation
                                   #   4. Environment snapshot
                                   #   5. Next-steps guide
zernel onboard share               # Generate shareable environment snapshot
zernel onboard sync env.yml        # Reproduce a teammate's environment
```
