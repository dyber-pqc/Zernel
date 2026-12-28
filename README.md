<p align="center">
  <h1 align="center">Zernel</h1>
  <p align="center"><strong>Zernel, powered by Dyber</strong></p>
  <p align="center">
    A Linux workstation for machine learning, with post-quantum cryptography built in.<br>
    <strong>Track every run. Give training the CPU first. Sign what you ship with ML-DSA.</strong>
  </p>
  <p align="center">
    <a href="https://github.com/dyber-pqc/Zernel/actions"><img src="https://github.com/dyber-pqc/Zernel/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--2.0-blue.svg" alt="License: GPL-2.0"></a>
    <a href="https://www.rust-lang.org/"><img src="https://img.shields.io/badge/rust-1.80%2B-orange.svg" alt="Rust 1.80+"></a>
    <a href="https://kernel.org/"><img src="https://img.shields.io/badge/linux-7.3%20with%20sched__ext-yellow.svg" alt="Linux 7.3 with sched_ext"></a>
  </p>
</p>

<p align="center">
  <img src="docs/images/launcher.png" alt="The Zernel desktop with the Zernel launcher open" width="900">
</p>

---

## What Zernel is

Zernel is a complete operating system image for people who train, evaluate
and serve models. It boots to a KDE Plasma 6 desktop with Zernel's own look,
and adds what a general-purpose distribution leaves you to put together:

- **Zernel ML Studio**, a code editor that records every training run, charts
  its metrics while it runs, compares runs and reads your datasets.
- **Run tracking from the terminal**: `zernel run train.py` records what the
  script prints, its settings, what it used of the machine and the files it
  wrote, with no change to the script.
- **A CPU scheduling policy for training runs**, loaded into the kernel
  through sched_ext, that gives runs the CPU first when the machine is busy.
- **Post-quantum cryptography you can use today**: ML-DSA signatures and
  ML-KEM encryption for files and models, a Quantum Readiness Center that
  scans the machine, and OpenSSH key exchange with ML-KEM.
- **Runs on other machines over SSH**, recorded here, with host keys checked
  by fingerprint.
- **Closed to the network by default**: a firewall that lets in SSH only,
  services that answer this machine only, and security updates that install
  by themselves.
- **Signed updates** from Zernel's own package repository, checked with
  Ed25519 by apt and a second time with ML-DSA-65.

Zernel is a preview. Everything below was tried as described under each
heading, mostly in virtual machines; what was not tried is said. The images
are built from this repository with `distro/iso/build-iso.sh`.

**Current build:** `20261228T032252Z` (desktop image, 3.3 GB), from commit
`f0a2249`. The image and the package repository are private previews:
access to [iso.dyber.org](https://iso.dyber.org) and
[apt.dyber.org](https://apt.dyber.org) comes from Dyber, Inc.

---

## Zernel ML Studio

<p align="center">
  <img src="docs/images/ml-studio-run-page.png" alt="A run in Zernel ML Studio: its settings, buttons and the loss and accuracy charts" width="900">
</p>

ML Studio is the editor of the VSCodium project with Zernel's extension and
look. Open it from the launcher by searching for **ML Studio**.

- **Runs.** Run a script as an experiment from the editor or with
  `zernel run`. The page of a run charts each metric over the run, shows its
  settings, the memory and processor it used, the files it wrote, your tags
  and a note of your own.
- **Runs table.** Every run side by side, to order by any result or setting,
  to filter, and to compare two.
- **Datasets.** CSV, TSV, JSON Lines and Parquet files are summarised
  column by column, and their rows shown 100 at a time.
- **Talk to a model.** A conversation with a model that Ollama, vLLM,
  llama.cpp or LM Studio serves. The model may look up your runs, metrics,
  logs, saved models and data files (and only read them); everything it
  looked up is listed above its reply so that the reply can be checked.
  **Ask a Model About This Run** writes the question for you.
- **Models you can vouch for.** **Save a Model** keeps a checkpoint with the
  run that wrote it (script and its SHA-256, settings, results) and signs the
  files and that account together with ML-DSA. The page of a model checks
  the signature and names any file that changed since.
- **Machines.** Runs on other machines over SSH, from the **Machines** list.
- **Setup from inside.** **New ML Project** makes a folder with a training
  script that runs as it is. **ML Tools** installs PyTorch, JAX, TensorFlow,
  Transformers, scikit-learn, Ollama and others for your user, without
  administrator rights.

<p align="center">
  <img src="docs/images/ml-studio-runs-table.png" alt="The runs table in Zernel ML Studio" width="900">
</p>

ML Studio is not an AI coding assistant: its conversations look at runs,
models and data, not at your code. The chat has been tried with small Qwen
2.5 models served by Ollama on a processor; small models get the numbers
right more often than the reasons. Details: [docs/ml-studio.md](docs/ml-studio.md).

---

## Run tracking from the terminal

```bash
zernel init my-experiment              # a folder with a training script that runs as it is
cd my-experiment
zernel run train.py --epochs 30 --lr 0.5   # runs it and records the run
zernel exp list                        # every run with its loss, accuracy and duration
zernel exp show <run>                  # one run: settings, metrics, machine use, files
zernel exp compare <run-a> <run-b>     # two runs side by side
zernel exp tag <run> baseline          # tags and notes of your own
zernel query "SELECT name, loss FROM experiments WHERE loss < 0.3 ORDER BY loss ASC"
zernel model save ./checkpoint --name classifier --tag v1
zernel data profile ./data/train.parquet
zernel data rows ./data/train.parquet --from 1000
```

`zernel run` reads values such as `loss: 0.42` from what a script prints,
NaN and powers of ten included, and records named arguments such as `--lr`
as the settings of the run. Nothing has to be imported in the script.

`zernel mcp` serves the same records to other AI assistants as a Model
Context Protocol server that only reads.

---

## Training runs get the CPU first

<p align="center">
  <img src="docs/images/scheduler-and-firewall.png" alt="zernel sched status with the policy on, and zernel secure firewall" width="900">
</p>

On a machine that is doing other work too, a training run's main process
and its data loader workers wait for CPUs like every other process. With
Zernel's scheduling policy on (`sudo zernel sched on`), every process of a
run started with `zernel run` is in a layer that gets the CPU first, while
the desktop stays responsive and everything else keeps a share. It is the
sched-ext project's scx_layered with Zernel's layers, running on the image's
Linux 7.3 kernel with sched_ext. It is off until you switch it on, and it
needs no change to the training script.

**Measured:** in a virtual machine with 8 CPUs, every one of them busy with
other work, a CPU training job kept 95 to 98% of its idle speed with the
policy on, against about a quarter under the kernel's own scheduler, and
92% with the other work marked `CPUWeight=idle` by hand. That is one job on
one machine; the policy knows nothing about GPUs. Tables and limits:
[docs/scheduler.md](docs/scheduler.md).

---

## Post-quantum cryptography

Data protected today by RSA or elliptic-curve key exchange can be recorded
now and decrypted once a large quantum computer exists. Zernel uses the
algorithms NIST standardised in 2024, ML-KEM (FIPS 203) and ML-DSA
(FIPS 204), through the system's OpenSSL 3.5.

<p align="center">
  <img src="docs/images/pqc-terminal.png" alt="zernel pqc keygen, sign and verify in a terminal" width="900">
</p>

```bash
zernel pqc keygen                        # ML-DSA-65 signing key; ML-KEM-768 and X25519 encryption keys
zernel pqc sign ./checkpoint             # one ML-DSA signature over every file in the folder
zernel pqc verify ./checkpoint           # fails unless every file is what was signed
zernel pqc encrypt weights.bin           # ML-KEM with X25519, then AES-256-GCM
zernel pqc decrypt weights.bin.zernel-enc
zernel model sign classifier:v1          # a saved model and the account of the run that wrote it
```

Keys and signatures are standard files, so anyone can check a signature
with the plain `openssl` command and the signer's public key.

### Quantum Readiness Center

<p align="center">
  <img src="docs/images/readiness-center.png" alt="The Quantum Readiness Center dashboard" width="900">
</p>

The Readiness Center scans this machine's SSH, TLS, certificates, keys and
package signatures for cryptography that a quantum computer could break,
scores it, and offers the fixes Zernel can make today: two for SSH (key
exchange with ML-KEM for the server and the client), each with a way back.
The same from a terminal: `zernel pqc scan`, `zernel pqc fixes`,
`zernel pqc fix` and `zernel pqc revert`. What it checks and what it cannot
see: [docs/pqc-readiness.md](docs/pqc-readiness.md).

### What is post-quantum and what is not

- **Post-quantum:** file and model signatures (ML-DSA), file encryption
  (ML-KEM with X25519), OpenSSH key exchange (`mlkem768x25519-sha256`, with
  any machine that offers it), and the second check of Zernel's package
  repository (ML-DSA-65).
- **Still classical:** SSH host keys and user keys (OpenSSH has no
  post-quantum signatures), the apt signature of the repository (Ed25519),
  and the boot chain.
- Zernel's encrypted file format has had no outside review, and nothing here
  is FIPS validated. [docs/pqc-audit.md](docs/pqc-audit.md) has the details,
  including what earlier versions of Zernel claimed and could not do.

---

## Runs on other machines

```bash
zernel machine add gpu --host 10.0.0.5 --user alice   # added to ~/.ssh/config
zernel machine host-key gpu           # the fingerprint, without logging in
zernel machine trust gpu --fingerprint SHA256:...   # once checked with whoever runs it
zernel run --on gpu train.py          # copies the folder there, runs it, records it here
zernel run --attach <run>             # follow a run again after the connection was lost
zernel exp fetch <run> checkpoints/last.pt
```

The run goes on when the connection is lost. Zernel connects only to a
machine whose host key you have checked, and each machine and run shows the
key exchange its connection used. Tried with test machines in containers;
not yet with a real GPU machine or a jump host. One run runs on one machine:
training across several machines at once is not part of it.
[docs/remote-machines.md](docs/remote-machines.md).

---

## ML tools on request

The image carries no ML frameworks: `zernel install` fetches them when you
ask, into a Python environment of your own (`~/.zernel/ml-env`), without
administrator rights.

```bash
zernel install --list
zernel install pytorch                 # the CUDA build where an NVIDIA GPU is found, the CPU build otherwise
zernel install jax transformers sklearn
zernel install pandas                  # pandas, pyarrow and polars
zernel install ollama                  # the Ollama model server, for this user
zernel doctor                          # what is installed and what is missing
```

---

## Closed to the network by default

New in build `20261228T032252Z`:

| | What it does |
|---|---|
| Firewall | Other machines reach SSH and nothing else until you allow more: `sudo zernel secure firewall allow 8443 --from 10.0.0.0/24` |
| zerneld | The GPU telemetry service answers this machine only, and other machines only with a token |
| Dashboard and data server | Answer this machine only unless started with `--listen` |
| Security updates | Looked for every day and installed by themselves, without restarting the machine |
| Repository password | Readable by root only, and in no package |

On a Zernel from an earlier build, `sudo apt upgrade` brings this build and
`sudo apt install zernel-firewall zernel-auto-updates` adds the firewall and
the updates. `zernel secure scan` checks all of it. Tried in virtual machines
and containers, not on a network of real computers. Ports Docker publishes
for containers are forwarded by Docker past the firewall.
[docs/hardening.md](docs/hardening.md).

---

## Updates from Zernel

Zernel's programs, ML Studio, the desktop's look and the Zernel fonts come
as packages from Zernel's own repository, so an installed Zernel is updated
with `sudo apt update` and `sudo apt upgrade`. apt checks the repository's
index with an Ed25519 key, and after every update Zernel checks it a second
time with an ML-DSA-65 signature: when that does not hold, nothing from
Zernel's repository is offered. Each package's version names its build, for
example `0.1.0+20261228T032252Z`.

### On a system you already run

The same packages install on Debian 13, Ubuntu 26.04 and Ubuntu 26.10.
Ubuntu 24.04 cannot take them, as its OpenSSL is older than 3.5. The
`zernel` command was tried on all three; ML Studio and the Zernel look on
Debian 13 only. [docs/install-on-debian-ubuntu.md](docs/install-on-debian-ubuntu.md).

---

## The desktop

<p align="center">
  <img src="docs/images/desktop.png" alt="The Zernel desktop" width="900">
</p>

KDE Plasma 6 with the Lattice Glass look: Zernel's launcher, a glass
taskbar with a GPU monitor, Zernel's wallpaper, icons and boot menu, and
the Selawik, Titillium Web and B612 Mono fonts.

---

## Try it

### In a virtual machine

1. Get the ISO from [iso.dyber.org](https://iso.dyber.org) (private preview,
   access from Dyber, Inc.) and check it against the SHA-256 on that page.
2. Create a 64-bit x86 virtual machine with 8 GB of memory and 4 cores.
3. Start it from the ISO and press Enter on **Start Zernel**. The desktop
   opens as the live user `zernel`; if anything asks for that user's
   password, it is `live`.

The live session starts in legacy BIOS and in UEFI, with Secure Boot on or
off, in the virtual machines tried. In Hyper-V, use the "Microsoft UEFI
Certificate Authority" Secure Boot template or turn Secure Boot off. A Zernel
installed to a disk does not start with Secure Boot on yet. In the live
session, what you install is held in memory and is gone after a restart.

### Build the image

```bash
sudo ./distro/iso/build-iso.sh --profile desktop
```

The `server` profile (no desktop) builds too; it is not published and not
covered by this page.

### Build from source

```bash
git clone https://github.com/dyber-pqc/Zernel.git
cd Zernel
cargo build --workspace --release
cargo test --workspace
```

`zernel pqc` needs OpenSSL 3.5 or later at run time.

---

## What is not there yet

- **GPU driver.** The NVIDIA driver is not on the image; it comes from
  NVIDIA's own repository. For the image's 7.3 kernel, NVIDIA's open driver
  620 built in a test, so GPUs older than the RTX 20 and GTX 16 series have
  no driver here. Without the driver there are no GPU figures, and Zernel
  does not make figures up in their place. GPU parts of `zernel run` and
  `zernel install pytorch` were tried with an NVIDIA GPU from a container
  only.
- **eBPF probes.** They are in the source tree (`zernel-ebpf`), not in the
  image. `zerneld` reports what `nvidia-smi` reports.
- **Commands not yet tried on a GPU machine:** `zernel gpu`, `bench`,
  `debug`, `serve`, `power`, `optimize`, `fleet`, `cluster`, `cost`, `job`
  with more than one node, and the commands below them in `zernel --help`.
  Treat them as previews.
- **Updates on an installed disk** have not been tried; updates from one
  build to the next were tried in the live session.
- No Zernel Store, Hardware Manager or Key Vault yet. Signing keys are files
  without a passphrase; keys in a TPM or another device are not supported.
- Nothing here is FIPS validated or a compliance product: `zernel audit`
  collects evidence, and whether a standard is met is for an auditor.

The audits behind these limits: [docs/ml-audit.md](docs/ml-audit.md) and
[docs/pqc-audit.md](docs/pqc-audit.md).

---

## zernel-run: mixed precision without code changes

`zernel-runtime` is a Python package in this repository (not on PyPI and not
on the images). Its `zernel-run` command starts a PyTorch script with BF16
mixed precision, TF32 matrix multiplication and CUDA allocator settings
applied for it:

```bash
pip install ./zernel-runtime
zernel-run train.py
zernel-run --verbose train.py          # what was applied
zernel-run --no-amp train.py           # without mixed precision
```

Measured by Dyber on one machine (RTX 4060, MiniGPT 119.8M parameters,
3 rounds of 50 steps per configuration):

| Configuration | Step time | Peak memory | Speed |
|---|---|---|---|
| PyTorch, FP32 | 376.64 +/- 43.24 ms | 5.40 GB | 1.0x |
| Mixed precision added by hand (2 lines) | 181.12 +/- 13.32 ms | 4.65 GB | 2.1x |
| `zernel-run`, no change to the script | 179.33 +/- 16.18 ms | 3.82 GB | 2.2x |

The gain is that of mixed precision, which `zernel-run` applies for you;
other models and GPUs will differ.

---

## Architecture

```
+---------------------------------------------------------------------+
|  Desktop and apps                                                    |
|  Plasma 6 Lattice Glass . Zernel ML Studio . Quantum Readiness       |
|  Center . Zernel Dashboard . launcher and panel widgets              |
+---------------------------------------------------------------------+
|  zernel command line (Rust)                                          |
|  run tracking . models . machines . pqc . sched . secure . install   |
|  mcp . data                                                          |
+---------------------------------------------------------------------+
|  Services                                                            |
|  zerneld (GPU telemetry, 127.0.0.1) . zernel-scheduler (scx_layered) |
|  zernel-pqcd . zernel-firewall (nftables) . automatic updates        |
+---------------------------------------------------------------------+
|  System                                                              |
|  Linux 7.3 with sched_ext . OpenSSL 3.5 (ML-KEM, ML-DSA) . OpenSSH   |
|  with hybrid ML-KEM key exchange . signed Zernel package repository  |
+---------------------------------------------------------------------+
|  Hardware                                                            |
|  64-bit x86 . NVIDIA GPUs with the vendor's driver, installed apart  |
+---------------------------------------------------------------------+
```

---

## Documentation

| Document | Description |
|----------|-------------|
| [ML Studio](docs/ml-studio.md) | The editor: runs, datasets, models, conversations with a model, machines |
| [Runs on other machines](docs/remote-machines.md) | SSH machines, host keys, key exchange, what was tried |
| [Scheduler](docs/scheduler.md) | The CPU scheduling policy for training runs: how it works, what it needs, what was measured |
| [Post-quantum readiness](docs/pqc-readiness.md) | The scan, the score and the fixes |
| [Hardening](docs/hardening.md) | Firewall, zerneld access, security updates, the repository password |
| [Debian and Ubuntu](docs/install-on-debian-ubuntu.md) | Zernel's packages on a system you already run |
| [CLI Reference](docs/cli.md) | The commands, with examples |
| [Configuration](docs/configuration.md) | Config files, environment variables, ports |
| [zerneld](docs/ebpf.md) | The telemetry daemon, its Prometheus metrics and WebSocket |
| [API Reference](docs/api.md) | Prometheus, WebSocket, JSON endpoints |
| [Architecture](docs/architecture.md) | System design, data flow, crate dependencies |
| [Installation](docs/installation.md) | Build from source, hardware requirements |
| [Kernel Config](docs/kernel-config.md) | Kernel options and sysctl settings |
| [Upgrade Guide](docs/upgrade.md) | Version compatibility, migration, rollback |
| [ML audit](docs/ml-audit.md) and [PQC audit](docs/pqc-audit.md) | What was checked, what was wrong, what was fixed |

---

## Technology stack

| Component | Language | Key libraries |
|-----------|---------|---------------|
| `zernel` command line | Rust | clap, ratatui, rusqlite, nom |
| Signing and encryption | Rust | OpenSSL 3.5 (ML-DSA, ML-KEM, X25519, AES-256-GCM) |
| CPU scheduling policy | Rust, JSON layers | scx_layered (sched-ext project), sched_ext |
| zerneld | Rust | hyper, tokio-tungstenite |
| Quantum Readiness Center | Rust | egui |
| Zernel ML Studio | JavaScript | VSCodium extension API |
| Web dashboard | Rust | axum, htmx, SSE |
| Desktop | QML | Plasma 6 plasmoids, Kvantum, a KWin window decoration |
| Base | Debian 13 (trixie) | Linux 7.3 from backports, OpenSSL 3.5 |

---

## License

- **Kernel components** (scheduler, eBPF, kernel config): [GPL-2.0](LICENSE)
- **CLI and enterprise features**: [Proprietary](LICENSE-ENTERPRISE)
- **Python SDK**: MIT

---

## Roadmap

- [x] Desktop image: Plasma 6 with the Lattice Glass look, Zernel branding, legacy BIOS and UEFI
- [x] Zernel ML Studio: runs, runs table, datasets with Parquet, conversations with a model, signed models
- [x] Run tracking with machine use, files, tags and notes; `zernel mcp`
- [x] Post-quantum file and model signatures and encryption (ML-DSA, ML-KEM) on OpenSSL 3.5
- [x] Quantum Readiness Center with reversible SSH fixes
- [x] sched_ext scheduling policy for training runs (scx_layered with Zernel's layers), measured in a VM
- [x] Runs on other machines over SSH
- [x] Signed package repository (Ed25519 and ML-DSA-65); packages for Debian 13 and Ubuntu 26.04/26.10
- [x] Firewall, local-only services, automatic security updates
- [ ] GPU setup: NVIDIA's driver with modules signed for Secure Boot, `zernel gpu setup`
- [ ] Secure Boot on installed disks, rollback with snapshots, unattended installs
- [ ] Kernel pinned and tested before each move; preview and stable channels; signed ISO checksums and SBOM
- [ ] Docker and Podman with the NVIDIA Container Toolkit; `zernel serve` with API keys and hybrid ML-KEM TLS
- [ ] Clusters with Slurm (k3s on request), RDMA checks, Prometheus monitoring
- [ ] Server edition and cloud images
- [ ] Benchmarks on data-centre GPUs

---

<p align="center">
  <strong>Zernel, powered by Dyber</strong><br>
  Copyright &copy; 2026 <a href="https://dyber.org">Dyber, Inc.</a>
</p>
