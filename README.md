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
  its metrics while it runs, compares runs, reads your datasets, signs your
  models, and lets a local model answer questions about your runs.
- **Run tracking from the terminal**: `zernel run train.py` records what the
  script prints, its settings, what it used of the machine and the files it
  wrote, with no change to the script.
- **A CPU scheduling policy for training runs**, loaded into the kernel
  through sched_ext, that gives runs the CPU first when the machine is busy.
- **Post-quantum cryptography you can use today**: ML-DSA signatures and
  ML-KEM encryption for files and models, and OpenSSH key exchange with
  ML-KEM.
- **A Quantum Readiness Center** that scans the machine's SSH, TLS, keys,
  certificates, models and packages, scores how ready it is, and applies
  the fixes that exist today, each shown before it is made and each with
  a way back.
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

ML Studio is the code editor for people who train and serve models. It is
the editor of the VSCodium project with Zernel's extension, Zernel's own
name and picture, and two themes of its own: Zernel Emerald (light) and
Zernel Obsidian (dark), which follow the desktop. Open it from the launcher
by searching for **ML Studio**. Run, Runs, Datasets, Talk to a Model and ML
Tools are buttons along the status bar, and every action is also in the
Command Palette (F1) under "Zernel".

Everything ML Studio shows comes from the `zernel` command line. Your
runs, data and models stay on this machine, there is no account to make,
and nothing about them is sent anywhere unless you talk to a model server
on another machine.

### Runs, charts and comparisons

Run the open script as an experiment, or start it with `zernel run` in a
terminal: either way the run appears in the **Runs** list beside the code.
The page of a run charts each metric over the run as it goes, and shows its
settings, its last values, the memory and processor it used (sampled every
few seconds), the files it wrote (with **Save as a Model** on a
checkpoint), your tags and a note of your own.

<table>
<tr>
<td width="50%" valign="top"><img src="docs/images/ml-studio-runs-table.png" alt="The runs table"><br><sub><b>Runs table.</b> Every run side by side, to order by any result or setting, filter by name, tag, note, state or setting, and pick the columns.</sub></td>
<td width="50%" valign="top"><img src="docs/images/ml-studio-compare.png" alt="Two runs compared"><br><sub><b>Compare.</b> Tick two runs: their metrics on the same charts, and how each last value changed from one to the other.</sub></td>
</tr>
</table>

### Datasets

<table>
<tr>
<td width="50%" valign="top"><img src="docs/images/ml-studio-dataset.png" alt="The summary of a CSV file"><br><sub><b>Summary.</b> Format, rows, columns, size and copies of rows; for each column its kind, what is missing and its range; how often each value of a column with few values appears; and what is worth a look, such as a column that is mostly empty.</sub></td>
<td width="50%" valign="top"><img src="docs/images/ml-studio-dataset-rows.png" alt="The rows of a CSV file"><br><sub><b>Rows.</b> The rows as they are in the file, 100 at a time, with a way to go to any row.</sub></td>
</tr>
</table>

CSV, TSV, JSON Lines and Parquet files (as pandas, pyarrow and polars write
them) are read without any Python tools installed. A `.parquet` file opens
in this page from the file list. The same from a terminal:
`zernel data profile` and `zernel data rows`.

### Talk to a model about your runs

<p align="center">
  <img src="docs/images/ml-studio-chat.png" alt="A conversation with qwen2.5:3b served by Ollama on this machine, which looked up the runs before it answered" width="900">
</p>

**Talk to a Model** opens a conversation with a model that a model server
offers: Ollama, vLLM, llama.cpp and LM Studio on this machine are found by
themselves, and a server elsewhere can be added with its address and key.
With the switch on, the model may look up what zernel recorded here: the
runs, how each metric went, their logs and settings, the saved models and
the data files of the open folder. Every lookup is listed above the reply,
the ones that failed too, and each opens to show exactly what the model was
given, so the reply can be checked against it.

The tools only read. For a server that is not on this machine the switch
starts off, because what the tools return would be sent there. **Ask a
Model About This Run**, on any run, writes the question for you. The
screenshot is qwen2.5:3b served by Ollama on the processor of a virtual
machine, and its answer is right. Small models get the numbers right more
often than the reasons, so check what they say against what they looked up.

Other assistants can use the same tools: `zernel mcp` is a Model Context
Protocol server on standard input and output.

### Models you can vouch for

<table>
<tr>
<td width="50%" valign="top"><img src="docs/images/ml-studio-model.png" alt="The page of a saved model with its ML-DSA signature checked"><br><sub><b>A saved model.</b> Checked when the page opens: signed and unchanged, or which file changed. Below: the key, ML-DSA-65, and where the model came from as the signer states it.</sub></td>
<td width="50%" valign="top"><img src="docs/images/ml-studio-ml-tools.png" alt="The ML Tools page"><br><sub><b>ML Tools.</b> An Install button for each tool <code>zernel install</code> knows, the build for this machine (CPU or CUDA) chosen by what it reports.</sub></td>
</tr>
</table>

**Save a Model** keeps a checkpoint together with the run that wrote it:
the script and its SHA-256, the settings and the results. Where you have a
key (`zernel pqc keygen`), the files and that account are signed together
with ML-DSA, so the account cannot be swapped without the signature
failing. A signature shows that these are the files and the account the
holder of the key signed; it does not show that the account is true. The
same from a terminal: `zernel model save`, `zernel model sign` and
`zernel model verify`.

### Setting up, and other machines

- **New ML Project** makes a folder with a training script that runs as it
  is, and asks for the arguments to run it with.
- **ML Tools** installs PyTorch, JAX, TensorFlow, Transformers, PEFT,
  scikit-learn, pandas, Jupyter and others for your user, without
  administrator rights. **Install Ollama on This Machine** and **Fetch a
  Model for Ollama** set up a model to talk to.
- Python files and notebooks run with those tools: choose the `ml-env`
  kernel in a notebook.
- **Machines** lists the hosts of your SSH settings. **Run the Open File on
  This Machine** runs a script there and records the run here (see
  [Runs on other machines](#runs-on-other-machines)).

ML Studio is not an AI coding assistant: its conversations look at runs,
models and data, not at your code. Details: [docs/ml-studio.md](docs/ml-studio.md).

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

The [Quantum Readiness Center](#quantum-readiness-center), below, scans the
whole machine for cryptography a quantum computer could break and offers
the fixes Zernel can make today.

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

## Quantum Readiness Center

<p align="center">
  <img src="docs/images/readiness-center.png" alt="The Quantum Readiness Center dashboard: next steps, the readiness score and a tile for each area" width="900">
</p>

The Quantum Readiness Center answers one question for the machine it runs
on: what here could a large quantum computer break, and what can be done
about it today? Open it from the launcher by searching for **Readiness**.
It is laid out like a server management console:

- **Dashboard**: what to do next as numbered steps, the readiness score,
  the one thing that needs attention, and a tile for each area with the
  state of every finding in it.
- **All Findings**, and a page for each area: a table with a filter, and
  for the selected finding what was measured, what to do, and its fix.
- **Keys and Certificates**: every public key and certificate the scan
  found, with its algorithm and where it is. Private keys are never read.
- **Changes**: every fix applied or taken out, who asked, and the score of
  each scan.

<table>
<tr>
<td width="50%" valign="top"><img src="docs/images/readiness-findings.png" alt="All findings"><br><sub><b>All Findings.</b> Each finding with its state, its area, what is at stake (secrecy of traffic, integrity of files, proof of identity) and whether a fix exists or it waits on other software.</sub></td>
<td width="50%" valign="top"><img src="docs/images/readiness-finding-and-fix.png" alt="A finding with what was measured and its fix"><br><sub><b>A finding.</b> What was measured, as the program itself reports it (here the key exchanges <code>ssh -G</code> lists), what to do, and the fix, with the same command for a terminal.</sub></td>
</tr>
<tr>
<td width="50%" valign="top"><img src="docs/images/readiness-confirm-fix.png" alt="The confirmation before a fix"><br><sub><b>Before a fix.</b> What it changes, what may stop working and how to take it out again, before anything happens. Then an administrator's password is asked for.</sub></td>
<td width="50%" valign="top"><img src="docs/images/readiness-changes.png" alt="The Changes page"><br><sub><b>Changes.</b> The fix and who asked for it, and the score of each scan: signing a model and the SSH client fix took this machine from 33 to 53.</sub></td>
</tr>
</table>

### What it checks

| Area | What is looked at | Protected when |
|---|---|---|
| SSH key exchange | What `sshd -T` accepts and `ssh -G` offers | Only hybrid post-quantum key exchange (`mlkem768x25519-sha256`, `sntrup761x25519-sha512`) |
| TLS | The OpenSSL version and its configuration; nginx where it serves TLS | OpenSSL 3.5 or later, and nothing limits it to classical groups, so `X25519MLKEM768` is offered first |
| WireGuard | Each peer in `/etc/wireguard` | Every peer has a preshared key |
| Saved models | Each model saved with `zernel model save` | It has an ML-DSA signature |
| Certificates | `/etc/ssl`, nginx, Apache, Let's Encrypt, local CAs, `/etc/zernel` | They use ML-DSA keys |
| SSH host and user keys, packages | The keys in use; how packages are verified | Not possible yet: OpenSSH has no post-quantum keys and packages are signed with OpenPGP |

Each finding is **PQC** (post-quantum only), **Hybrid PQC** (post-quantum
and classical together), **Quantum-vulnerable** (RSA or elliptic curves
alone: fine today, breakable by a large quantum computer), **Weak today**
(DSA, RSA under 2048 bits) or **Not determined**, with the reason. A finding
appears only where there is something to look at.

### The score

Each finding is weighted by what an attacker gains from breaking it: 3 for
the secrecy of traffic, which can be recorded today and decrypted later; 2
for the integrity of stored files such as models and packages; 1 for proof
of identity, which is only at risk from the day a quantum computer exists.
The score is the weight of what is protected as a share of the whole, from
0 to 100. Findings that wait on other software still count against it, and
the dashboard says how many points are waiting.

### The fixes

| Fix | What it does | Taken out with |
|---|---|---|
| SSH server | Accept only hybrid post-quantum key exchange: one file in `/etc/ssh/sshd_config.d` | `sudo zernel pqc revert ssh-server-pq-kex` |
| SSH client | Offer only hybrid post-quantum key exchange: one file in `/etc/ssh/ssh_config.d` | `sudo zernel pqc revert ssh-client-pq-kex` |
| Sign models | An ML-DSA signature beside each unsigned saved model | `zernel pqc sign-models --remove` |

A fix writes one file of its own and edits nothing else. It checks the
result by reading the settings back from the program (`sshd -T`, `ssh -G`),
reloads the SSH server without closing open sessions, and takes its file
out again if any step fails. Clients older than OpenSSH 9.0 cannot log in
to a server with the server fix, and the confirmation says so.

On an installed system every fix asks for an administrator's password; the
live session lets its own user through. Every fix applied or taken out, and
every attempt that failed, is recorded with the time and who asked.

The same from a terminal:

```bash
zernel pqc scan                          # scan now and show the report
zernel pqc report                        # the newest report, without scanning
zernel pqc inventory                     # the keys and certificates found
zernel pqc fixes                         # the fixes, what each changes and what may stop working
sudo zernel pqc fix ssh-client-pq-kex
sudo zernel pqc revert ssh-client-pq-kex
zernel pqc history                       # past scores and changes
```

### What it is not

The scan reports what it measured on this machine; it does not probe the
network or other hosts, and it cannot see what the other end of a
connection accepts, programs with their own TLS code (browsers, Go and Java
programs), disk encryption or hardware tokens. A score of 100 is not a
certification: the CNSA 2.0 dates on the dashboard are shown for reference,
and the console does not assess compliance with them or with any standard.

Under the console is `zernel-pqcd`, a service on the system bus that does
the scanning and the fixes; the console only draws what it reports, and
other programs can ask it too. Details: [docs/pqc-readiness.md](docs/pqc-readiness.md).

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
