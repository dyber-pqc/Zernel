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

Scaffold a new ML project.

```bash
zernel init my-project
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

### `zernel run <script> [args...]`

Run a training script with automatic experiment tracking.

```bash
zernel run train.py
zernel run train.py --epochs 10 --lr 0.001
```

What happens:
1. Creates a new experiment entry in the local SQLite store
2. Records the git commit hash (if in a git repo)
3. Launches the script via Python
4. Captures stdout/stderr in real time
5. Extracts metrics from output (loss, accuracy, lr, throughput, etc.)
6. Periodically saves metrics to the experiment store
7. On completion, records final status and duration

**Recognized metric patterns:**
- `loss: 1.234` or `loss=1.234`
- `accuracy: 0.95` or `acc=0.95`
- `grad_norm: 0.89`
- `learning_rate: 3e-4` or `lr=0.001`
- `throughput: 412` or `samples/s: 412`
- `epoch: 5` or `step: 4821`
- `perplexity: 12.3` or `ppl: 12.3`
- `eval_loss: 1.1`

### `zernel watch`

Full-screen terminal dashboard showing real-time training metrics.

```bash
zernel watch
```

Dashboard panels:
- **GPU Utilization**: per-device utilization bars with memory usage
- **Training Metrics**: loss, step progress, ETA
- **eBPF Telemetry**: CUDA launch latency, NCCL duration, DataLoader wait, PCIe bandwidth
- **Scheduler Phase**: current ML workload phase indicator

Keyboard shortcuts:
- `q` / `Esc` -- quit
- `r` -- reset demo state

> **Note**: Currently runs in demo mode with simulated data. Connect to a running zerneld instance for live telemetry (coming in Phase 4).

### `zernel exp list`

List all tracked experiments.

```bash
zernel exp list
zernel exp list --limit 50
```

Output:
```
ID                           Name                     Status      Loss   Acc    Duration
-----------------------------------------------------------------------------------------------
exp-20260330-142315-a1b2c3d4 llama3-finetune          Done      1.1870  0.8340 2h 14m
exp-20260330-120100-e5f6g7h8 llama3-baseline          Done      1.2341  0.8210 1h 42m
```

### `zernel exp show <id>`

Show full details of an experiment.

```bash
zernel exp show exp-20260330-142315-a1b2c3d4
```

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

Delete an experiment from the store.

```bash
zernel exp delete exp-001
```

### `zernel model save <path>`

Save a model checkpoint to the local registry.

```bash
zernel model save ./checkpoints/epoch-10 --name llama3-v1 --tag production
```

Saves: checkpoint files + git commit + metadata.

### `zernel model list`

List all registered models.

```bash
zernel model list
```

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

Checks: OS, Python, NVIDIA driver, CUDA, PyTorch, PyTorch CUDA, Git, zerneld status, experiment DB.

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
  models/
    registry.json           # Model registry index
    <model-name>/
      <tag>/                # Checkpoint files
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `ZERNEL_LOG` | `zernel=warn` | Log level filter |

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
zernel bench all               # Full 5-test benchmark suite
zernel bench quick             # 5-minute smoke test
zernel bench gpu               # GPU compute TFLOPS at multiple matrix sizes
zernel bench nccl              # Multi-GPU NCCL bandwidth
zernel bench dataloader --workers 8     # DataLoader throughput
zernel bench memory            # GPU memory allocation latency
zernel bench e2e --model resnet50 --iterations 100   # Training throughput
zernel bench report            # Generate report
```

## ML Debugger (`zernel debug`)

```bash
zernel debug why-slow          # 4-step diagnosis: GPU util, CPU, memory, recommendations
zernel debug oom               # GPU OOM analysis with 6 fix suggestions
zernel debug nan train.py      # Run with torch anomaly detection (traces NaN source)
zernel debug hang              # NCCL deadlock diagnosis (env var configuration)
zernel debug checkpoint ./ckpt # Verify structure, shapes, dtypes, size
zernel debug trace train.py    # Run with CUDA_LAUNCH_BLOCKING=1 + stack traces
```

## Dataset Management (`zernel data`)

```bash
zernel data profile ./dataset.parquet  # Stats: rows, columns, schema, size
zernel data profile ./images/          # Dir: file count, extensions, total size
zernel data split ./data --train 0.8 --val 0.1 --seed 42   # Reproducible split
zernel data shard ./data --shards 64   # Shard for distributed training
zernel data cache ./data --to /nvme/cache   # rsync to fast storage
zernel data benchmark --workers 8      # DataLoader throughput by worker count
zernel data serve ./data --port 8888   # HTTP file server for multi-node
```

## Inference Server (`zernel serve`)

```bash
zernel serve start ./model             # Auto-detect engine (vLLM/TRT/ONNX)
zernel serve start ./model --engine vllm --replicas 4   # Tensor-parallel
zernel serve start ./model --quantize int8              # Quantized inference
zernel serve list                      # Show running inference servers
zernel serve stop my-model             # Stop server
zernel serve benchmark http://localhost:8080 --qps 100  # Load test
```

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

## Package Manager (`zernel install`)

```bash
zernel install pytorch         # Install PyTorch + CUDA
zernel install ollama          # Install Ollama local LLM
zernel install jupyter         # Install Jupyter Lab
zernel install vllm            # Install vLLM inference
zernel install deepspeed       # Install DeepSpeed
zernel install langchain       # Install LangChain
zernel install all             # Install everything
zernel install --list          # Show all 25+ available tools
```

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
zernel power carbon            # Carbon footprint estimate (kWh → CO2)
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
