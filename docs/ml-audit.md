# ML, AI and LLM audit

Date: 2026-11-10. Audited at commit `750ca76` on branch `zernel-by-dyber`.
The scheduler, the observability daemon, the dashboard, the Python SDK,
the install scripts, the kernel settings and every ML command of the CLI
are byte for byte the same on `main` (last changed 2026-04-03), and so
are the claims quoted below. Everything here applies to what is public.

Scope: `zernel-scheduler`, `zernel-ebpf` (installed as `zerneld`),
`zernel-dashboard`, `zernel-sdk`, `tests`, the ML commands of
`zernel-cli`, `distro/scripts`, `distro/sysctl`, `distro/systemd`, and
every statement about ML, GPUs, the scheduler and observability in the
README, the docs and the website. The post-quantum commands were audited
separately in [pqc-audit.md](pqc-audit.md).

Method: the source was read in full. Then three things were run:

- the desktop ISO built from this commit (build `20261110T215927Z`),
  booted in a virtual machine with no GPU;
- every ML command of the `zernel` binary that gives information, on a
  machine with no GPU and no PyTorch;
- the scheduler and the daemon built the way the ISO builds them.

No machine with an NVIDIA GPU was available. What a command does on such
a machine is taken from the source, and each table says which verdicts
were confirmed by running. Each finding names the line it comes from.

This is an engineering audit. It is not a performance evaluation: no
speed, energy or cost figure was measured here.

## Summary

1. **The shipped image does not schedule anything and probes nothing.**
   The sched_ext scheduler and the eBPF probes are behind a build
   feature that is off, and the ISO build leaves it off. Both services
   say so in their own logs.
2. **The kernel on the image cannot run a sched_ext scheduler at all.**
   Its configuration has `CONFIG_SCHED_CLASS_EXT` not set.
3. **On a machine with no NVIDIA GPU, `zerneld` invents four 80 GB GPUs**
   and serves them as metrics, on every network interface, with nothing
   that marks them as simulated. `zernel watch` shows them under the
   label `[LIVE]`, and `zernel doctor` reports the daemon as OK.
4. **On a machine with a GPU, the scheduler's one real effect is on power
   settings.** It sets GPU clock and power limits with `nvidia-smi` and
   caps every CPU at 1.2 GHz. The cap is not taken back when the service
   is stopped the normal way.
5. **"Phase detection" is one test:** GPU utilisation above 80. None of
   the other inputs is ever filled in.
6. **Much of the command line cannot do what its help says.** Eleven
   commands were run here and failed on Python they generate themselves,
   which is a syntax error on any machine. Others print success without
   doing the work, or print fixed numbers as if they had been measured.
7. **The published benchmark numbers cannot be reproduced** from
   anything in the repository. The ML stack the README calls
   pre-installed is not on the image.
8. **A small core does real work:** running a script and recording the
   experiment, listing and querying experiments, the model registry,
   environment snapshots, local and SSH jobs, and the commands that read
   `nvidia-smi`.
9. Kernel settings for an ML server are applied to every machine,
   desktops included: 2 GiB of memory is reserved as huge pages on a
   machine with 8 GiB.

Section 10 answers the question this audit was asked for: none of this
calls for a separate platform. It calls for making the existing one
tell the truth, and then building on the core that works.

## 1. What the shipped image does

Confirmed on the booted desktop ISO, in a virtual machine with 8 GiB of
memory and no GPU.

Both services are enabled at build time (`distro/iso/build-iso.sh`, the
`02-zernel-services` hook) and start with no options
(`distro/systemd/zerneld.service:17`,
`distro/systemd/zernel-scheduler.service:18`). Their first log lines:

```
zernel_scheduler: running in userspace-only mode (BPF feature disabled)
zernel_ebpf::loader: BPF feature disabled — running in stub mode
zernel_ebpf: no BPF or nvidia-smi available, using simulator
zernel_ebpf: zerneld ready metrics_port=9091 ws_port=9092 source=simulator
```

What follows from that on this machine:

| Observed | Detail |
|---|---|
| Invented telemetry is served | `curl http://127.0.0.1:9091/metrics` returns `zernel_gpu_memory_used_bytes{pid="1000",gpu_id="0"} 83767590912` and the same for GPUs 1 to 3. The word "simulated" appears nowhere in the output |
| It is served to the network | `zerneld` listens on `0.0.0.0:9091` and `0.0.0.0:9092` |
| Invented alerts are logged | 56 `gpu_oom_warning` alerts in the journal a few minutes after boot, one batch every 5 seconds |
| `zernel watch` shows it as live | The screen is headed `Zernel Watch [LIVE]` and shows four GPUs at 99 to 100 percent with about 78 GB each, "CUDA launch p50=245us" and "NCCL allreduce p50=44ms", on a machine with no GPU. The desktop's own indicator in the same screenshot says "GPU: N/A" |
| `zernel doctor` approves | `[OK] zerneld: running on port 9091` |
| The kernel has no sched_ext | `/boot/config-6.12.116+deb13-amd64` has `# CONFIG_SCHED_CLASS_EXT is not set`, and `/sys/kernel/sched_ext` does not exist |
| The ML stack is absent | No PyTorch, `nvidia-smi`, `nvcc`, Ollama, Jupyter or vLLM. `/opt/zernel/setup-ml-stack.sh` is there to install them |
| Memory is reserved | `HugePages_Total: 1024` of 2 MiB each: 2 GiB of 8 GiB set aside, `MemAvailable` 4.3 GiB with a desktop and one terminal open |

## 2. The scheduler

**A real sched_ext program is in the repository and is not built.**
`zernel-scheduler/src/bpf/zernel_sched.bpf.c:217-227` defines a
struct_ops scheduler with select_cpu, enqueue and dispatch callbacks.
`zernel-scheduler/build.rs:2-28` builds it only under the feature `bpf`.
The feature is off by default (`zernel-scheduler/Cargo.toml:10`), and
the ISO is built with `cargo build --workspace --release` and no
features (`distro/iso/build-iso.sh:210`). The builder image has no clang
and no libbpf (`distro/iso/Dockerfile.iso-builder:85-92`), and the
`vmlinux.h` the program includes (line 19) is not in the repository. It
was not possible to check here whether the program compiles or passes
the kernel's verifier.

**Without the feature it decides nothing.** It logs "userspace-only
mode" (`src/main.rs:243`) and runs a loop every 100 ms
(`src/main.rs:282-420`). The scheduling decision it computes is thrown
away.

**What the phase detector is given.** Process ids come from
`nvidia-smi --query-compute-apps`, all assigned to GPU 0
(`src/main.rs:73`). The only input filled in is `gpu_utilization`: one
number for the whole GPU, copied to every process (`src/main.rs:314-321`).
I/O wait, CPU bursts, sync times and the NCCL flag are never filled in,
so `phase_detector.rs:97-138` can return two answers: GpuCompute when
utilisation is above 80, or Unknown. The README names five phases
(README.md:122).

**What a detected phase changes**, on a machine with an NVIDIA GPU (from
the source, not run here):

- `nvidia-smi -pm 1` at start (`src/main.rs:261-262`), then
  `nvidia-smi -i 0 -lgc` and `-pl` on GPU 0 (`src/main.rs:145`, `150`).
- `scaling_max_freq` of every CPU is written
  (`src/main.rs:169`, `179`), to 1,200,000 kHz during GPU compute.
- The values are put back only on Ctrl+C (`src/main.rs:400-418`), to a
  fixed `-pl 115` and 3.6 GHz whatever the machine had. systemd stops a
  service with SIGTERM, so after `systemctl stop zernel-scheduler` or a
  crash the CPUs stay capped at 1.2 GHz until something else resets
  them.

**NUMA and multi-tenant.** The NUMA topology is read from sysfs
(`numa.rs`), but CPU loads are never filled in, and the only path to the
kernel is a BPF map that the BPF program never reads. Multi-tenant mode
is off by default (`config.rs:120`), and the calls that would register a
tenant are made only from tests.

**The benchmark harness** `zernel-scheduler/benches/scheduler_bench.rs`
says at lines 7 to 9 that it cannot import the crate. It times
hand-written copies of an if, a match and a minimum. It cannot produce a
scheduling, latency or throughput number.

## 3. The daemon, the dashboard and the SDK

**Probe sources exist and nothing loads them.** `zernel-ebpf/src/bpf/`
holds uprobes for `cuMemAlloc_v2`, `cuMemFree_v2`, `cuLaunchKernel` and
NCCL calls, and kprobes for `vfs_read` and `do_futex`. The feature `bpf`
is off by default (`zernel-ebpf/Cargo.toml:10`) and in the ISO. With the
feature on, loading is still commented out (`src/loader.rs:112-143`),
probes are marked active without being loaded, and the "BPF" branch runs
the `nvidia-smi` reader (`src/main.rs:126`, marked TODO).

**How the source of data is chosen** (`src/main.rs:92-116`): the option
`--simulate`, then BPF (never, in the shipped build), then `nvidia-smi`
if it is installed, then the simulator. A machine without the NVIDIA
driver therefore always gets the simulator, without being asked.

**The simulator** (`src/simulator.rs:17-56`) is a fixed formula: four
GPUs at about 78 GiB, CUDA latencies of 142 to 342 microseconds,
all-reduce times of 34 to 63 ms, DataLoader waits of 8 to 14 ms. Nothing
in the Prometheus output, the WebSocket stream or the JSON
(`src/aggregation.rs:49-148`) says where the data came from. Only the
start-up log does.

**With a GPU**, `src/fallback.rs:43-48` records GPU memory used and
total. Utilisation and temperature are parsed and dropped.

**Declared and never called:** `gpu_watchdog.rs`, `nccl_priority.rs`,
`power.rs` and `prefetch.rs` (`src/main.rs:16-21`). The NCCL network
priority, the GPU watchdog, the daemon's power control and the
"predictive prefetch" of README.md:450 do not run.

**Dashboard.** `zernel-dashboard` relays the daemon's stream to the
browser and reads experiments, jobs and models from `~/.zernel`. It
heads the stream "eBPF Metrics" (`src/routes.rs:45`) whatever the
source, and loads a script from unpkg.com (`src/routes.rs:236-237`). Its
unit is installed and not enabled.

**Python SDK.** `zernel-sdk/python` is a `setup.py` and an
`__init__.py` with a version number. It does nothing. `docs/api.md:96`
calls it planned; README.md:31 presents `pip install zernel-runtime` as
working.

**Tests.** `tests/` runs the CLI's `init`, `run`, `exp list`, `doctor`,
`query`, `model` and `job list`, and checks that unsafe names are
refused. Nothing tests BPF, a GPU, the daemon or the scheduler.

## 4. The command line

Verdicts:

- **Real**: does the work itself.
- **Wraps**: runs a named program, and works where that is installed.
- **Partial**: part real, part not.
- **Fixed**: prints fixed or invented values as results.
- **Broken**: cannot run as written.
- **Stub**: prints advice or "coming later" and does nothing.

"Ran" means the verdict was confirmed by running the command here.
Paths are under `zernel-cli/src/commands/`.

### 4.1 Training and experiments

| Command | Verdict | What it really does | Evidence |
|---|---|---|---|
| `init` | Real | Creates four folders, `zernel.toml`, and a `train.py` whose body is `pass` | init.rs:10-54 |
| `run` | Real, ran | Runs `python3`, reads metrics from its output with nine patterns, stores the experiment in SQLite | run.rs:59-157 |
| `exp list`, `show`, `compare` | Real, ran | Reads the SQLite store. Hyperparameters are always empty: `run` never records them | run.rs:39 |
| `exp delete` | Real | Removes the database row. The log folder stays | experiments/store.rs:142 |
| `query` (ZQL) | Real, ran | SELECT, WHERE with AND, ORDER BY, LIMIT over experiments, jobs and models, applied in memory | zql/executor.rs:127-188 |
| `log` | Real | Prints, searches or follows the saved output | log.rs:49-83 |
| `watch` | Partial, ran | Live over a WebSocket to the daemon. With no daemon, a canned demo. With the daemon on its simulator, invented data headed `[LIVE]` | watch.rs:51-211 |
| `model save`, `list` | Real, ran | Copies a checkpoint into `~/.zernel/models` and keeps a registry file | model.rs:158-190 |
| `model deploy` local | Wraps | Starts vLLM through `python3`. If it is missing, prints advice and exits with success | model.rs:250-289 |
| `model deploy` docker | Wraps | Writes a Dockerfile from `vllm/vllm-openai`, then `docker build` and `push` | model.rs:299-336 |
| `model deploy` sagemaker | Broken | A fixed bucket `s3://zernel-models`, a role ARN with no account number, failures ignored, and "Endpoint:" printed regardless | model.rs:372, 399, 414-439 |
| `job submit` local | Wraps, ran | Runs `torchrun` or `accelerate` and logs the output | job.rs:245-299 |
| `job submit` ssh | Wraps | Copies the script and starts one `torchrun` per host over `ssh` | job_ssh.rs:56-162 |
| `job submit` k8s | Wraps | Writes a Kubeflow PyTorchJob and applies it with `kubectl`. The script must already be in the image | job_k8s.rs:108-192 |
| `job list`, `status` | Real, ran | SQLite and the last lines of the log | job.rs:376-480 |
| `job cancel` | Partial | Stops a local process. SSH and Kubernetes jobs store nothing to cancel, and the code that would cancel them is never called | job.rs:490-524, job_ssh.rs:232, job_k8s.rs:198 |
| `env show`, `snapshot`, `diff` | Real, ran | Records the OS, Python, driver, CUDA, torch and pip packages | env.rs:54-138 |
| `env reproduce` | Wraps | Writes a requirements file and runs `pip install` | env.rs:169-174 |
| `env export` | Real | Writes a Dockerfile and overwrites `./requirements.txt`. The help offers conda; it is not built | env.rs:183-206 |
| `notebook` | Wraps, ran | `jupyter lab` and `nbconvert`. `start` listens on every interface | notebook.rs:44-112 |
| `doctor` | Real, ran | Real checks, except that anything listening on port 9091 counts as the daemon | doctor.rs:198-217 |

### 4.2 Serving, data, hub and cloud

| Command | Verdict | What it really does | Evidence |
|---|---|---|---|
| `serve start` vllm | Wraps | Starts vLLM. "Replicas" is passed as `--tensor-parallel-size`, which is a different thing | serve.rs:101-128 |
| `serve start` trt | Wraps | Starts `tritonserver` and ignores how it exits | serve.rs:137-147 |
| `serve start` onnx | Stub | Starts a web server with no routes: there is nothing to send a request to | serve.rs:152-157 |
| `serve list` | Partial, ran | Tests whether five fixed ports are open | serve.rs:177 |
| `serve logs` | Stub | "coming in future release" | serve.rs:202 |
| `serve benchmark` | Broken | The generated Python is a syntax error, and it would only call `/v1/models` | serve.rs:212-232 |
| `hub push`, `pull`, `list`, `search` | Real, ran | Copies folders under `~/.zernel/hub`. There is no server. A failed copy is not noticed | hub.rs:108-121 |
| `hub serve` | Stub | Prints a URL, then "coming in future release" | hub.rs:210-212 |
| `marketplace publish`, `browse`, `download`, `my` | Real, ran | The same: a local folder. `download` prints "Done." if the copy failed | marketplace.rs:132-135, 213-216 |
| `marketplace deploy` | Stub | Prints a `zernel serve` command | marketplace.rs:221 |
| `data profile` | Partial, ran | Counts for folders, CSV and JSON are real. The Parquet path is a syntax error whose message is dropped | data.rs:85-101 |
| `data split`, `shard` | Broken | Would move the user's files in place. The generated Python is a syntax error | data.rs:178-221 |
| `data benchmark` | Broken | Ignores the path given and times random tensors. Also a syntax error | data.rs:226-233 |
| `data cache`, `serve` | Wraps | `rsync`, and Python's built-in web server | data.rs:197, 244 |
| `cloud launch` lambda | Wraps | Calls the Lambda Labs API with `curl`. The key is on the command line, `--gpus` is ignored, the reply is saved whatever the status | cloud.rs:90-110 |
| `cloud launch` aws, vast | Stub | Prints commands with made-up names (`ami-zernel`) | cloud.rs:120-133 |
| `cloud destroy` | Stub | Deletes a local file. Instances that were launched keep running and keep costing | cloud.rs:174 |
| `cloud pricing` | Fixed, ran | A table of prices typed into the source, with no date | cloud.rs:194-205 |
| `migrate job`, `checkpoint`, `resume` | Stub | Sends a signal, waits five seconds, prints advice. Nothing is migrated | migrate.rs:68-95, 154-179 |
| `onboard setup` | Partial | Asks "Continue anyway? (y/n)" and does not read the answer. Prints "complete" whatever happened | onboard.rs:67, 100-107 |

### 4.3 GPUs, tuning, power and fleet

| Command | Verdict | What it really does | Evidence |
|---|---|---|---|
| `gpu status`, `top`, `mem`, `temp`, `health` | Wraps, ran | Reads `nvidia-smi`. Without it: an error | gpu.rs:52-64 |
| `gpu kill` | Wraps | Sends a signal to each process on the GPU and counts it as killed without checking | gpu.rs:213, 221 |
| `gpu lock`, `unlock` | Stub | Writes a file under `~/.zernel/gpu-locks` that nothing reads | gpu.rs:236-241 |
| `gpu power --limit` | Wraps | `nvidia-smi -pl`, result checked | gpu.rs:281 |
| `bench all`, `quick` | Partial, ran | Two of five tests can run (matrix multiply, memory copy). The other three are syntax errors | bench.rs:95-118, 130, 146, 162 |
| `bench gpu`, `dataloader`, `memory`, `e2e` | Broken | Each is a one-line Python program that is a syntax error | bench.rs:185, 209, 226, 244 |
| `bench nccl` | Stub | Names a script, `nccl_bench.py`, that is not in the repository | bench.rs:198-199 |
| `bench report` | Stub, ran | "coming in a future release" | bench.rs:255 |
| `debug why-slow` | Real, ran | GPU, load and memory read from the machine. The advice is fixed text | debug.rs:54-152 |
| `debug oom`, `checkpoint` | Broken | Syntax errors. `checkpoint` also loads the file with `weights_only=False` | debug.rs:167-169, 215-216 |
| `debug hang` | Stub | Prints environment variables to set | debug.rs:200-208 |
| `optimize` (all eight) | Partial | Reads GPU capability and searches the script's text. Nothing is applied to the machine. Every gain it states (3 to 4x, 60 to 70 percent, 2 to 3x) is text in the source | optimize.rs:116-135, 394-396, 668 |
| `optimize auto` | Partial | Writes a copy of the script with a header that turns on TF32 and sets an allocator variable. The mixed-precision change is a comment | optimize_auto.py:19-71 |
| `tune analyze` | Partial, ran | Memory, cores and NUMA are detected. Network speed is not: it is 25,000 or 100,000 Mb/s by rule, shown as detected | tune.rs:117 |
| `tune apply` | Wraps | `sysctl -w`. Any failure is reported as "requires root", then "Parameters applied" | tune.rs:345-361 |
| `power status` | Wraps, ran | `nvidia-smi` | power.rs:42 |
| `power enable` | Fixed | Prints a table of phases and "10-20% energy" and "Phase-aware power management active". It ran `nvidia-smi -pm 1` and ignored the result | power.rs:88-100 |
| `power disable` | Partial | Resets clocks and limits, ignores the results, always prints "reset" | power.rs:115-121 |
| `power energy` | Fixed | Ignores the experiment asked for. Multiplies the draw at this moment by 1 and 24 hours | power.rs:126, 152-155 |
| `power carbon` | Fixed, ran | The draw at this moment times a default of 0.42 kg per kWh | power.rs:26, 196 |
| `power profile` | Real | Samples `nvidia-smi` while a script runs | power.rs:216-254 |
| `autopilot run` | Partial | Passes the script's output through and reads loss values. Prints "Stopping." and does not stop anything | autopilot.rs:71, 192, 226 |
| `profile run` | Broken, ran | The wrapper it writes fails on an undefined name. The fallback prints the text `{h2d_ms:.2f}` as it stands | profile.rs:62, 88, 109-123 |
| `profile timeline`, `cuda` | Wraps | `nvidia-smi` once a second, and `nsys` | profile.rs:164-235 |
| `cluster add`, `status`, `ssh`, `run`, `sync` | Wraps | `ssh` and `rsync` from a list in `~/.zernel/cluster/nodes.json`. The GPU count is whatever was typed | cluster.rs:21-217 |
| `cluster drain` | Fixed | Sets a field nothing reads, then says "New jobs will not be scheduled to this node" | cluster.rs:260-264 |
| `fleet status` | Partial, ran | This machine's `nvidia-smi` only. It never contacts another machine | fleet.rs:112-121 |
| `fleet costs`, `plan` | Fixed, ran | Real hours times prices typed into the source: 2.50, 1.50 and 4.00 dollars per GPU hour | fleet.rs:152-165, 297-298 |
| `fleet idle` | Partial | One reading. The duration asked for is ignored, and "$60/day" is fixed | fleet.rs:179, 206 |
| `fleet reclaim` | Partial | Runs `nvidia-smi -pl 50`, ignores the result, prints "Power reduced to 50W" | fleet.rs:235-238 |
| `fleet rightsize` | Stub | Fixed advice | fleet.rs:259-262 |
| `fleet health` | Real, ran | Probes versions and three ports. It reported "Zernel CLI MISSING" from inside the Zernel CLI | fleet.rs:311-357 |
| `cost summary`, `job` | Partial, ran | Counts from the job store. "GPU-hours" is wall-clock time, not multiplied by GPUs | cost.rs:53-99 |
| `cost user`, `report` | Stub, ran | "coming in enterprise edition" | cost.rs:89, 121 |
| `cost budget` | Fixed | Writes a file and promises "Alerts will fire". Nothing reads the file | cost.rs:127-129 |

### 4.4 Generated Python that cannot run

Many commands build a Python program on one line and pass it to
`python3 -c`. A `for`, `if`, `with` or `while` cannot follow a semicolon
in Python, so the program is rejected before its first import, on any
machine, with or without a GPU. The commands print their headings
first, so the failure reads like a skipped test.

Confirmed by running, each printed `SyntaxError`: `bench gpu`,
`bench dataloader`, `bench memory`, `bench e2e`, `debug oom`,
`debug checkpoint`, `serve benchmark`, `data split`, `data benchmark`,
and three of the five tests of `bench all` and `bench quick` (nccl,
dataloader, trainstep).

From the source only, because these two discard the error message:
`data profile` for a Parquet file, and `data shard`.

`profile run` fails for other reasons (section 4.3).

### 4.5 Defects that affect safety

- **Host keys are not checked.** `cluster` and `job submit` over SSH use
  `StrictHostKeyChecking=no`, and log in as root by default
  (cluster.rs:96, job_ssh.rs:61, 78).
- **Remote commands are built without escaping.** The command sent to
  each host is joined from the script name and its arguments as plain
  text (job_ssh.rs:96-143). An argument with a quote or a semicolon runs
  as shell on every node.
- **File names are pasted into Python source** (debug.rs:189, 215;
  serve.rs:155, 214; data.rs:90, 180, 210; profile.rs:62, 235), and
  script arguments into the Kubernetes manifest (job_k8s.rs:26).
- **An API key on the command line** (cloud.rs:90-110), where other
  users of the machine can read it.
- **Open ports.** `zerneld` serves on every interface
  (`zernel-ebpf/src/metrics_server.rs:29`, `websocket_server.rs:31`), as
  does `notebook start`.
- **Unpinned downloads run as root.** `distro/scripts/setup-ml-stack.sh`
  installs every package without a version (lines 41 to 104) and runs
  `curl -fsSL https://ollama.ai/install.sh | sh` (line 111).
  `distro/scripts/zernel-install` does the same (line 21) and runs
  registry entries through `eval` (lines 122, 136).

## 5. Benchmarks and numbers

`docs/benchmark-results.txt` states results for an NVIDIA A100-SXM4-80GB
with PyTorch 2.10.0+cu128 (lines 3 to 6) and gives no date. It lists
seven tests. `zernel bench` has five, two of which can run, and has no
host-to-device or mixed-precision test. No file in the repository prints
"[1/7]" as a benchmark step or the heading of that file. The notebook
that would produce such numbers has empty outputs. The CI workflow runs
only the Rust micro-benchmarks. Where these numbers came from could not
be determined.

The same figures are on the website as "Verified A100 benchmarks"
(website/index.html:183) and as scripted output in the animated demo
(website/demo.html:90). The 1.8x in that file is mixed precision in
PyTorch, which is not a Zernel feature.

The README's own comparison (2.2x, README.md:26) is stated for an RTX
4060 and a 120 million parameter model. Line 43 says what produced it:
mixed precision, TF32 and an allocator setting, "what an experienced
engineer gets by adding AMP manually". It is a PyTorch setting, not an
effect of the scheduler or the kernel. The wrapper it names,
`zernel-run`, is `pip install zernel-runtime`, which the SDK folder does
not contain (section 3).

Two figures in the README do not agree with themselves. Line 83 gives
7.96 J against 15.98 J and calls it 45 percent less: it is 50 percent.
The same row gives 12.0 W for 7.96 J and 28.0 W for 15.98 J, which makes
the step 16 percent slower, not the 4.8 percent stated.

The yearly saving per rack is $4,000 to 8,000 in README.md:151 and
$840 to 1,680 in website/demo.html:134.

## 6. Kernel settings and install scripts

`distro/sysctl/99-zernel.conf` is installed on every image. Confirmed on
the booted desktop: `vm.nr_hugepages = 1024`, `vm.swappiness = 0`,
`vm.overcommit_memory = 1`, `vm.dirty_ratio = 40`. The file's comment
calls the huge pages "1GB" (line 10); they are 2 GiB.

The file also sets `net.ipv4.tcp_congestion_control=bbr` (line 18). On
the booted image the value was `cubic`: that setting did not take
effect. The cause was not looked into.

The kernel is the base release's stock `linux-image-amd64`. Nothing
uses `distro/kernel/config/zernel-x86_64`, and `distro/kernel/patches`
is empty.

CUDA is not bundled, which is right: the ISO configures NVIDIA's
repository and key and installs nothing from it. `docs/installation.md`
says so at lines 229 to 234.

## 7. Public claims the code does not support

Each line gives where the claim is made and where the code contradicts
it. The same claims are repeated in `docs/technical-reference.md`, the
website and the blog post; the README is cited as the first place.

| Claim | Where | What is true |
|---|---|---|
| "This isn't a userspace library. It's a BPF program loaded into the Linux kernel" | README.md:138 | The shipped scheduler logs "userspace-only mode (BPF feature disabled)", and the kernel has no sched_ext (sections 1, 2) |
| The scheduler "detects five ML workload phases in real time" | README.md:122 | One test on one number: GPU utilisation above 80 (section 2) |
| "5 eBPF probes (real-time, zero overhead)" | README.md:448 | No probe is loaded, in any build (section 3) |
| "Detects OOM conditions before they happen" | docs/ebpf.md:50 | The daemon reads GPU memory from `nvidia-smi`, or invents it |
| "Every tool does real work. No stubs. No 'coming soon.'" | README.md:181 | Sections 4.1 to 4.4. Five commands print "coming" themselves |
| "Proven: 2.2x Faster Training" | README.md:26 | A PyTorch setting, measured once on a desktop GPU (section 5) |
| "55% less energy per training run" | README.md:45 | Derived from the 2.2x. Not measured |
| "59% faster" context switches, "36x lower variance" | README.md:72 | The scheduler that would be measured is not built. No harness in the repository produces this |
| "10-20% energy reduction ... <1% throughput impact" | README.md:151, website/index.html:106 | Text in `power.rs:94`. No measurement in the repository |
| "the only system that adjusts GPU clocks per training phase" | README.md:142 | The clocks are set on one condition, for GPU 0 only (section 2) |
| GPU utilisation from "60-80%" to "90-98%" | README.md:107 | No measurement in the repository |
| "Predictive prefetch (scheduler signals DataLoader)" | README.md:450 | `prefetch.rs` is never called |
| "Pre-installed CUDA, PyTorch, JAX, vLLM, Ollama" | README.md:110, 322; website/index.html:237; docs/kernel-config.md:119 | None is on the image (section 1). `docs/installation.md:229` says the opposite |
| "Verified A100 benchmarks" | website/index.html:183 | Not reproducible (section 5). README.md:494 lists A100 benchmarks as not done |
| A100 and H100 "Full test suite" | docs/installation.md:117 | No test in the repository touches a GPU |
| `model deploy --target sagemaker` gives an "AWS endpoint" | README.md:234 | Cannot work as written (section 4.1) |
| `fleet reclaim` "saves $60/GPU/day" | README.md:263 | A fixed figure. The command does not check that anything changed |
| "Enterprise-scale GPU fleet management for 100-10,000+ GPUs" | docs/cli.md | `fleet` reads this machine only |
| "Desktop: GNOME + GPU dashboard" | website/index.html:236 | The desktop is Plasma since Phase 1 of this branch |

`docs/cli.md:85` says `zernel watch` "currently runs in demo mode with
simulated data". That note is honest and the screen is not: with the
daemon running, the same data is headed `[LIVE]`.

The count of tools is "50+", "40+" and "60+" in three places in the
README (lines 179, 364, 488).

## 8. What is sound and can be built on

- **Experiment tracking.** `zernel run` really runs a script, reads its
  metrics and stores the run. `exp`, `log` and `query` read it back. It
  has unit tests and an integration test. Its gaps are small and known:
  only the last value of each metric is kept, hyperparameters are not
  recorded, the Hugging Face trainer's `{'loss': 2.1}` format does not
  match, and error output is not saved.
- **The model registry and the local hub.** Simple and real. They are
  what `zernel pqc sign-models` signs.
- **Environment snapshots** (`env show`, `snapshot`, `diff`, `export`).
- **Distributed jobs** over `torchrun`, SSH and Kubernetes, once the
  escaping and host key defects are fixed.
- **Reading the GPU** through `nvidia-smi`: `gpu status`, `power status`,
  `power profile`, `debug why-slow`, `profile timeline`.
- **The sched_ext and eBPF sources.** They are real code that has never
  been built into a release. They are a research item, not a feature.
- **The decision not to bundle CUDA**, and to install the ML stack on
  demand.

## 9. What must not be claimed until it is fixed

- That Zernel has a sched_ext scheduler, an ML-aware scheduler, phase
  detection, or any scheduling effect on training.
- That Zernel has eBPF observability, CUDA or NCCL tracing, or any
  number that would come from it.
- Any speedup, energy saving, utilisation gain or cost saving. None can
  be reproduced from the repository.
- That the ML stack is pre-installed.
- That benchmarks were verified on an A100 or an H100.
- Deployment to SageMaker, a model hub service, a marketplace, live
  migration, fleet management of more than one machine, cost budgets
  with alerts.
- "No stubs."

## 10. Recommendation

**Zernel does not need a separate platform, edition or product for ML,
AI and LLM work.** Nothing found here is a missing product. Every gap is
a defect or an unbuilt feature in crates that already exist, and a new
platform would inherit all of them. The smallest set of changes that
makes the existing system a credible base is this, in order:

1. **Stop the invented data.** `zerneld` uses its simulator only when
   started with `--simulate`. Without a GPU it reports that there is
   none. Every output names its source. It listens on localhost. The
   unit is not enabled on machines without an NVIDIA GPU. This is the
   one finding that puts false information in front of a user of the
   image today.
2. **Stop the scheduler service changing power settings by default.**
   Do not enable it. If it is kept as a power governor, call it that,
   restore the machine's own values on every exit, and remove the CPU
   cap or justify it with a measurement.
3. **Correct the claims** in the README, the docs and the website
   (section 7), as was done for the post-quantum claims. Remove the
   benchmark figures until something in the repository reproduces them.
4. **Fix or remove the commands that cannot run** (section 4.4), the
   ones that print success without checking, and the fixed gains. Put
   the generated Python in files with tests instead of one-line strings.
5. **Fix the safety defects** of section 4.5 before the SSH and
   Kubernetes paths are offered to anyone.
6. **Make the server tuning a choice.** Apply `99-zernel.conf` to the
   server profiles, not to desktops.
7. **Then build on the working core**: experiment tracking, the
   registry, environment snapshots and jobs, with signed models
   (`zernel pqc`) as what sets it apart.

The sched_ext scheduler and the eBPF probes are worth pursuing only as
a separate, measured piece of work: a kernel built with sched_ext, a
build that includes the BPF programs, and benchmarks that anyone can
run. Until that exists they should not be described as part of the
product.

## 11. After the audit

The first item of the recommendation was carried out on 2026-11-10.
Sections 1 and 3 describe the state before it.

- **`zerneld` no longer invents figures by itself.** Its simulator runs
  only under `--simulate`. With no NVIDIA driver it serves one series,
  `zernel_telemetry_source{source="none"}`, and no alerts.
- **Every output names its source**: `nvidia-smi`, `simulator` or
  `none`, in the metrics, the stream and `/json`. Alerts are raised only
  from real figures.
- **The service is not started without the driver.** `zerneld.service`
  has `ConditionPathExists=/usr/bin/nvidia-smi`, and is no longer
  described as an eBPF daemon.
- **`zernel watch`** takes its label from the source the daemon states,
  shows no figures where there are none, shows "not measured" in place
  of zeros, and exits with a message when the daemon is not running.
  The built-in figures are behind `zernel watch --demo` and labelled
  invented.
- **`zernel doctor`** reads the stated source: only real figures pass.
- **The dashboard** says where its figures come from and shows none
  from a daemon that does not say.

Checked by running the daemon three ways (no driver, `--simulate`, and
a stand-in `nvidia-smi` reporting two GPUs) and on a booted ISO.

Not changed: the ports still listen on every interface (section 4.5),
and the scheduler service (item 2) is as it was. The claims of
section 7 are still in the README and on the website.

The record of a run, which section 4 found thin, was filled in on the
same day so that an editor could be built on it (Zernel ML Studio,
`zernel-desktop/apps/ml-studio`). Section 4 describes the state before.

- **Settings are recorded.** `zernel run` keeps the named arguments of
  the script, and not the values of ones that look like secrets.
- **Every metric reading is kept**, in `metrics.jsonl` beside the log.
  Before, only the last value of each survived.
- **A run that is stopped ends as `Interrupted`**, with its record
  finished, whether by Ctrl+C, a closed terminal or a signal. A run
  whose `zernel` was killed is reported as interrupted too, where it
  used to read as running for ever. A script that cannot be started is
  recorded as failed.
- **Output is read as it is printed** (Python is asked not to buffer),
  and bytes that are not UTF-8 no longer stop the reading.
- **`exp delete` removes the folder of the run** with its log.
- **`exp list`, `exp show` and `model list` take `--json`** (docs/cli.md).

- **The log holds the error output too.** It used to hold only standard
  output, so the log of a run that failed did not say why.
  `exp show --json` gives the last lines of the log.
- **`data profile` summarises a file in Rust**: kinds, missing values,
  different values, copies of rows and the balance of the labels, for
  CSV, TSV and JSON Lines, with `--json`. It no longer calls Python, and
  for a Parquet file it says that those are not read yet, where it used
  to fail without a word. `data split`, `shard` and `benchmark` were
  still broken then; the next list covers them. Parquet files are read
  since 2026-11-16, and `data rows` gives the rows a page at a time
  (docs/cli.md).
- **Metrics in powers of ten and NaN are read** since 2026-11-16. Before,
  a loss printed as `1.5e-05` was kept as 1.5, the dicts the Trainer of
  Hugging Face prints were not read, and a loss printed as `nan` was not
  read at all, so a run that diverged kept its last finite loss in its
  record and looked as if it had ended well. The history now names a
  reading that was not a number, and the record keeps no stale value
  for it (docs/cli.md, `zernel run`).

Checked by the unit tests and by integration tests that run, fail,
interrupt and kill real scripts.

The commands that could not run (section 4.4) were fixed on 2026-11-11.
Section 4 describes the state before.

- **No Python is built from text any more.** What these commands ask of
  PyTorch is in three files, `zernel-cli/python/bench.py`, `debug.py`
  and `profile_run.py`. They are part of the program as they are
  written, a test compiles each of them, and file names reach them as
  arguments. They start under the interpreter that `zernel run` uses.
- **Nothing passes for done when it was not.** Without PyTorch each of
  these commands says so, names the interpreter and
  `zernel install pytorch`, and fails. `bench gpu`, `bench memory` and
  `debug oom` say that they need an NVIDIA GPU, and fail, on a machine
  without one. No figure is printed in either case.
- **`bench all` and `bench quick`** run four tests on the device PyTorch
  has, and name it: matrix multiply, a tensor copy, a DataLoader over
  samples held in memory, and training steps of one layer. The NCCL
  test and `bench nccl` are removed: they named a script that is not in
  the repository.
- **`bench dataloader`** times one pass per number of workers, over
  samples held in memory or, given a folder, over its files.
- **`bench e2e`** times training steps of a torchvision model on made-up
  images, on the GPU or the processor.
- **`debug oom`** prints the free and used memory of each GPU as the
  driver reports it. Its tips no longer state gains.
- **`debug checkpoint`** loads with `weights_only=True`, lists entries,
  shapes and kinds, counts the tensors and looks for NaN. A file that
  holds more than tensors and plain values is refused, not unpickled.
- **`debug nan` and `profile run`** run the script by its name, with
  its arguments, where its path used to be pasted into a program.
- **`profile run`** profiles the whole script with `torch.profiler`,
  prints the table and saves a trace under `~/.zernel/profiles`. The
  fallback that printed `{h2d_ms:.2f}` as it stands is gone, and so is
  `--steps`, which nothing used. `profile cuda` only runs `nsys`, and
  says so when it is missing, where it used to run the script with
  nothing recording.
- **`data split` and `data shard`** are done in Rust for CSV, TSV and
  JSON Lines files. They write new files and never touch the one they
  read, an existing part is replaced only with `--force`, and `--seed`
  repeats a split. A folder is refused: files are no longer moved.
- **`data benchmark`** reads every file under the path it is given and
  reports megabytes and files per second. It no longer times random
  tensors.
- **`serve benchmark`** sends chat requests to a server that speaks the
  OpenAI API and reports how many succeeded, the median and the 95th
  percentile of the time to a reply, and tokens per second when the
  server reports token counts. A server that does not answer is an
  error.

Checked by unit tests (among them the load test against a stand-in
server inside the test), by integration tests that start `zernel`, and
by running each command with and without PyTorch.

Run with PyTorch 2.15 on a processor: `bench all`, `bench quick`,
`bench dataloader` over memory and over a folder, `bench e2e` with
resnet18, `debug checkpoint`, `debug nan`, `profile run`. `serve
benchmark` was run against a test server and, on the live image, against
an Ollama with a small model. Not run, for want of an NVIDIA GPU:
`bench gpu`, `bench memory`, `debug oom`, the GPU side of every other
test, and `profile cuda` with `nsys` installed.

Left as they were: `bench report`, `serve logs` and `serve start` with
the onnx engine are still stubs (section 4).

`zernel install` was rebuilt on the same day. Before, it could not
install one Python tool on the image: it ran `pip install` against the
Python of the system, which refuses that, then printed that
`zernel-install` was not on the path and reported success. Its own help
named `zernel install --list`, which the command line rejected. It ran
its entries through `eval`, and fetched Ollama by piping a script from
the network into a shell (section 4.5).

- **It is part of `zernel` now** (`zernel-cli/src/commands/install.rs`),
  not a shell script. `distro/scripts/zernel-install` and
  `setup-ml-stack.sh`, which installed everything as root without
  versions, are gone from the repository, the image and the disk
  installer.
- **Python tools go into an environment of the user**,
  `~/.zernel/ml-env`, created on the first install. Nothing needs root
  and the Python of the system is not changed.
- **Every command starts Python from that environment**
  (`zernel-cli/src/python.rs`), so `zernel run` finds what
  `zernel install` installed. An interpreter the user names or an
  environment they activated comes first.
- **The build follows the machine.** With no NVIDIA GPU that a driver
  reports, PyTorch, JAX, TensorFlow and FAISS are installed in their
  builds for the processor. What builds on PyTorch installs PyTorch
  first, in the same build.
- **A tool is imported after it is installed**, and one that does not
  import is a failure. A failed install ends with an error.
- **Ollama is fetched as a named release and checked** against a SHA-256
  in the source. It is unpacked for the user and run as a service of
  the user on 127.0.0.1. Nothing is piped into a shell, and nothing runs
  as root. `--remove` takes it out again.
- **`zernel doctor`** names the Python it found and where it comes from,
  no longer fails a machine for having no NVIDIA GPU, and says whether
  an Ollama answers.
- **Zernel ML Studio** runs Python files with the same environment as
  soon as it exists.

Checked on the desktop image without a GPU: all seventeen Python tools
of the list other than `vllm` installed into one environment and
imported, PyTorch, JAX and TensorFlow computed, `zernel run` and a
notebook used the environment, and Ollama was installed, answered with a
model, and was removed, in the live session. The builds for NVIDIA GPUs
were only installed and imported on a machine without one.

## What was not verified

- Anything on a machine with an NVIDIA GPU: the scheduler's power and
  CPU frequency changes, `nvidia-smi` based commands with a GPU present,
  and whether 50 W or the reset options are accepted by real hardware.
- Whether the BPF sources compile or load.
- Whether vLLM accepts the quantization values `serve` passes, whether
  the Lambda Labs API accepts a launch without an SSH key name, and
  whether current `kubectl` still accepts the `--short` flag that
  `job_k8s.rs:99` uses to detect it.
- Why the `bbr` setting did not apply on the booted image.
- Where the numbers in `docs/benchmark-results.txt` came from.
- How an installed system, as opposed to the live image, uses
  `distro/packages/nvidia-stack.list`.
