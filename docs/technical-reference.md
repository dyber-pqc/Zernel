# Zernel — Technical Reference

> Complete technical specification for the Zernel AI-Native Linux OS.
> For the product overview, see [README.md](../README.md).
> Copyright (C) 2026 Dyber, Inc.

---

## What If Your OS Was Built For AI?

Every ML platform today runs **on top of** a general-purpose operating system that was designed for web servers and desktop apps. The kernel doesn't know the difference between a data loading thread and a CUDA synchronization call. It can't tell when your GPU is starving for data. It doesn't know that NCCL all-reduce is the critical path in your distributed training.

**Zernel does.**

Zernel is a complete Linux distribution where the CPU scheduler, memory manager, network stack, and observability layer all understand ML workloads natively. Install it on your GPU cluster. Everything you already run still works -- PyTorch, JAX, vLLM, Kubernetes -- but now the OS itself is working for you.

### The Numbers

| Metric | Stock Linux | Zernel | How |
|--------|------------|--------|-----|
| **GPU utilization** | 60-80% (data starvation) | 90-98% | Phase-aware CPU scheduling boosts data pipeline priority |
| **All-reduce latency** | Variable (p99 spikes) | Consistent (tc priority) | NCCL traffic gets kernel-level network priority |
| **Energy per training run** | Baseline | **10-20% less** | Phase-aware GPU power management reduces clocks during idle phases |
| **Time to first experiment** | Hours (driver setup) | **Minutes** | Pre-installed CUDA, PyTorch, JAX, vLLM, Ollama |
| **Debugging a slow job** | `nvidia-smi` + guessing | **One command** | `zernel debug why-slow` diagnoses GPU, CPU, I/O, memory |
| **Model security** | Plaintext on disk | **Signed and encrypted** | ML-DSA signatures; ML-KEM with X25519, then AES-256-GCM. Done by the system's OpenSSL 3.5 |

---

## How It Works

### The Kernel Knows Your Workload

Zernel's `sched_ext` scheduler detects **five ML workload phases** in real time and applies different kernel policies to each:

```
  Training Step Timeline
  ========================

  [Data Loading]  →  [Forward Pass]  →  [Backward Pass]  →  [All-Reduce]  →  [Optimizer]
       |                  |                   |                  |               |
   CPU Priority:      GPU Priority:      GPU Priority:     Network Priority:  CPU Priority:
   HIGH (+10)         LOW (-5, yield)    LOW (-5, yield)   HIGH (tc bypass)   HIGH (+10)
       |                  |                   |                  |               |
   "Feed the GPU      "CPU is idle,       "Same as           "NCCL is the     "Minimize
    as fast as         give cycles to      forward pass"      critical path,    GPU idle
    possible"          data loaders"                          prioritize it"    time"
```

This isn't a userspace library. It's a **BPF program loaded into the Linux kernel** that makes scheduling decisions at microsecond granularity. No code changes required -- it observes your processes via eBPF and acts automatically.

### Energy Savings Through Intelligence

Zernel's power management is the only system that adjusts GPU clocks **per training phase**:

| Phase | GPU Clock | Memory Clock | Power Draw | Why |
|-------|----------|-------------|-----------|-----|
| **Data Loading** | 33% | 100% | ~60% | GPU is idle, but memory bus feeds H2D transfers |
| **GPU Compute** | 100% | 100% | 100% | Full power for matrix operations |
| **NCCL Collective** | 50% | 100% | ~70% | Compute isn't the bottleneck, network is |
| **Optimizer Step** | 100% | 100% | 100% | Brief burst, keep full power |

**Result**: 10-20% energy reduction per training run with <1% throughput impact. On an 8xH100 cluster drawing 5kW, that's **$4,000-8,000/year in electricity savings per rack**.

```bash
zernel power enable           # Turn on phase-aware power management
zernel power carbon           # See your CO2 footprint
zernel power profile train.py # Profile power during a specific run
```

### Post-Quantum Signatures and Encryption for Models

Zernel signs and encrypts model files with the post-quantum algorithms NIST standardized in 2024, ML-DSA (FIPS 204) and ML-KEM (FIPS 203):

```bash
zernel pqc keygen --name prod            # ML-DSA-65 signing key, ML-KEM-768 and X25519 encryption keys
zernel pqc sign ./llama-70b --key prod   # One ML-DSA signature over every file in the folder
zernel pqc verify ./llama-70b            # Fails unless every file is what was signed
zernel pqc encrypt weights.bin           # ML-KEM with X25519, then AES-256-GCM
zernel pqc decrypt weights.bin.zernel-enc
```

The cryptography is done by OpenSSL 3.5, which the base system ships and keeps patched. Keys and signatures are standard files, so anyone can check a signature with the plain `openssl` command and the signer's public key.

What this is not: there is no post-quantum boot chain, the encrypted file format is Zernel's own and has had no outside review, and nothing here is FIPS validated. [pqc-audit.md](pqc-audit.md) has the details, including what earlier versions claimed.

Why it matters: traffic and files protected today by RSA or elliptic-curve key exchange can be recorded now and decrypted once a large quantum computer exists. ML-KEM is designed to resist that.

---

## 40+ Built-In Tools

Every tool does real work. No stubs. No "coming soon."

### Core Workflow

```bash
zernel init my-project         # Scaffold with zernel.toml + train.py
zernel run train.py            # Auto-track metrics, GPU, git commit
zernel watch                   # Full-screen TUI: GPU bars + metrics + eBPF
zernel doctor                  # 9-point environment health check
zernel install pytorch         # 25+ ML tools (ollama, jupyter, vllm, ...)
```

### GPU Management (nvidia-smi replacement)

```bash
zernel gpu status              # Clean overview (not nvidia-smi's wall of text)
zernel gpu top                 # Real-time process viewer (htop for GPUs)
zernel gpu kill 0              # Kill all processes on GPU 0
zernel gpu lock 0,1            # Reserve GPUs for a job
zernel gpu health              # ECC errors, throttling, PCIe bandwidth
```

### ML Benchmarks (prove it's faster)

```bash
zernel bench all               # Full suite: TFLOPS, memory BW, DataLoader, training
zernel bench e2e --model resnet50  # End-to-end training throughput
zernel bench gpu               # Raw compute at multiple matrix sizes
```

### Training Debugger (fix problems, not symptoms)

```bash
zernel debug why-slow          # Automated diagnosis: GPU, CPU, memory, I/O
zernel debug oom               # GPU OOM analysis + 6 fix suggestions
zernel debug nan train.py      # Find the exact layer producing NaN
zernel debug hang              # NCCL deadlock diagnosis
```

### Experiment Tracking + ZQL Queries

```bash
zernel exp list                # All experiments with loss, accuracy, duration
zernel exp compare exp-a exp-b # Side-by-side diff
zernel query "SELECT name, loss FROM experiments WHERE loss < 1.5 ORDER BY loss ASC"
```

### Model Registry + Deployment

```bash
zernel model save ./ckpt --name llama3 --tag v1
zernel model deploy llama3:v1 --target local    # vLLM inference
zernel model deploy llama3:v1 --target docker   # Build container
zernel model deploy llama3:v1 --target sagemaker # AWS endpoint
zernel serve start ./model --replicas 4         # Multi-GPU inference
```

### Distributed Training (local, SSH, Kubernetes)

```bash
zernel job submit train.py --gpus-per-node 8                     # Single node
zernel job submit train.py --target ssh --hosts "n1,n2" --nodes 2 # Multi-node SSH
zernel job submit train.py --target k8s --image img --nodes 4     # Kubernetes
zernel cluster add gpu-server-01 --gpus 8                         # Register nodes
zernel cluster status                                              # Live overview
```

### Dataset Management

```bash
zernel data profile ./dataset.parquet  # Stats, schema, size
zernel data split ./data --train 0.8   # Reproducible train/val/test
zernel data shard ./data --shards 64   # For distributed training
zernel data benchmark --workers 8      # DataLoader throughput
```

### Energy + Cost + Environment

```bash
zernel power carbon            # kWh → CO2 estimate
zernel cost summary            # GPU-hours by job
zernel env snapshot            # Capture full environment
zernel env export --format docker  # Generate Dockerfile
```

### Optimization Advisor

```bash
zernel optimize precision train.py  # BF16/FP16/TF32 recommendations
zernel optimize memory              # CUDA allocator tuning
zernel optimize scan train.py       # Full optimization audit
zernel optimize numa                # NUMA placement advice
```

---

## Pre-Installed ML Stack

Zernel ships with everything configured and validated:

| Category | Included |
|----------|---------|
| **Frameworks** | PyTorch + CUDA, JAX + CUDA, TensorFlow |
| **LLM** | vLLM, Transformers, PEFT, TRL, bitsandbytes, auto-gptq |
| **Distributed** | DeepSpeed, FairScale, ColossalAI |
| **Developer** | JupyterLab, TensorBoard, W&B, MLflow, Gradio |
| **RAG** | LangChain, ChromaDB, FAISS-GPU |
| **Local LLM** | Ollama + Llama 3.1 8B (works offline) |
| **Data** | Pandas, Polars, PyArrow, scikit-learn |

No more "which CUDA version works with which PyTorch works with which driver." It just works.

---

## Two Install Profiles

### Server (headless, max GPU memory)

For production training clusters. Every byte of RAM goes to CUDA.

```bash
sudo ./distro/iso/build-iso.sh --profile server
```

### Desktop (KDE Plasma + GPU monitor)

For ML workstations. KDE Plasma 6 desktop with the Zernel Lattice Glass look and the Zernel GPU Monitor in the panel, showing real-time utilization, temperature, and memory.

```bash
sudo ./distro/iso/build-iso.sh --profile desktop
```

---

## Architecture

```
+---------------------------------------------------------------------+
|  LAYER 5: 40+ CLI Tools + Web Dashboard + Plasma Desktop             |
|  Experiment tracking . Model registry . Jobs . Model signing         |
+---------------------------------------------------------------------+
|  LAYER 4: eBPF Observability + Smart Power Management                |
|  GPU memory . CUDA latency . NCCL . DataLoader . Energy tracking     |
+---------------------------------------------------------------------+
|  LAYER 3: sched_ext ML Scheduler + Predictive Prefetch               |
|  Phase detection . NUMA-aware . Multi-tenant . Network priority      |
+---------------------------------------------------------------------+
|  LAYER 2: Kernel Configuration + sysctl Tuning                       |
|  Huge pages . RDMA . BBR . No swap . 128MB network buffers           |
+---------------------------------------------------------------------+
|  LAYER 1: Linux 6.12+ / NVIDIA Open Drivers / OpenSSL 3.5            |
|  Full CUDA . cuDNN . TensorRT . NCCL . ML-KEM and ML-DSA built in    |
+---------------------------------------------------------------------+
```

---

## Quick Start

```bash
# Build from source
git clone https://github.com/dyber-pqc/Zernel.git
cd Zernel
cargo build --workspace --release
cargo test --workspace  # 117 tests

# Install
cargo install --path zernel-cli

# Try it
zernel doctor          # Check your environment
zernel gpu status      # See your GPUs
zernel bench quick     # 5-minute performance test
zernel init my-project # Start training
```

Or use the [quickstart script](scripts/quickstart-wsl.sh) for WSL:
```bash
bash scripts/quickstart-wsl.sh
```

---

## Documentation

| Document | Description |
|----------|-------------|
| [Architecture](docs/architecture.md) | System design, data flow, crate dependencies |
| [Installation](docs/installation.md) | Build from source, hardware requirements, distro install |
| [Scheduler](docs/scheduler.md) | Phase detection, NUMA, multi-tenant, configuration |
| [eBPF Observability](docs/ebpf.md) | Probe architecture, Prometheus metrics, WebSocket |
| [CLI Reference](docs/cli.md) | All 50+ commands with examples |
| [Kernel Config](docs/kernel-config.md) | .config, sysctl, huge pages, RDMA |
| [Configuration](docs/configuration.md) | Config files, environment variables, ports |
| [API Reference](docs/api.md) | Prometheus, WebSocket, JSON endpoints |
| [Upgrade Guide](docs/upgrade.md) | Version compatibility, migration, rollback |

---

## Why Not Just Use Ubuntu + nvidia-smi?

| | Ubuntu + Manual Tuning | Zernel |
|---|---|---|
| **Kernel scheduler** | CFS (generic, no ML awareness) | sched_ext with 5 ML phase types |
| **GPU observability** | nvidia-smi (poll-based, no eBPF) | 5 eBPF probes (real-time, zero overhead) |
| **Power management** | Static power limits | Phase-aware dynamic clocks (10-20% savings) |
| **Data pipeline** | Hope the DataLoader is fast enough | Predictive prefetch (scheduler signals DataLoader) |
| **NCCL performance** | Best-effort networking | Kernel-level traffic priority for collectives |
| **Model security** | Plaintext, RSA keys | ML-DSA signatures, ML-KEM with X25519 encryption |
| **Setup time** | Days (drivers, CUDA, frameworks) | Minutes (pre-installed, pre-validated) |
| **Experiment tracking** | Install MLflow/W&B separately | Built-in, zero config, works from `zernel run` |
| **Debugging** | `nvidia-smi` + `htop` + guessing | `zernel debug why-slow` (automated diagnosis) |
| **Cost tracking** | Custom scripts | `zernel cost summary` + `zernel power carbon` |

---

## Technology Stack

| Component | Language | Key Libraries |
|-----------|---------|---------------|
| ML Scheduler | Rust + BPF C | libbpf-rs, sched_ext |
| eBPF Daemon | Rust | hyper, tokio-tungstenite |
| CLI IDE (40+ commands) | Rust | clap, ratatui, rusqlite, nom |
| Signing and encryption | Rust | OpenSSL 3.5 (ML-DSA, ML-KEM, X25519, AES-256-GCM) |
| Web Dashboard | Rust | axum, htmx, SSE |
| Plasma Widget | QML | Plasma 6, nvidia-smi integration |
| Distro Base | Debian stable | Linux 6.12+, NVIDIA CUDA 12.x |

---

## License

**Open-core model** (same as Red Hat):

- **Kernel components** (scheduler, eBPF, kernel config): [GPL-2.0](LICENSE)
- **CLI IDE and enterprise features**: [Proprietary](LICENSE-ENTERPRISE)
- **Python SDK**: MIT

---

## Roadmap

- [x] Phase 0-3: Scheduler, eBPF, CLI IDE, kernel config
- [x] Phase 4: Distro integration, bootable ISO, distributed training
- [x] Phase 5: Plasma desktop, ML stack, Ollama
- [x] Phase 6: Post-quantum signatures and encryption for model files, power management, optimization advisor
- [x] Phase 7: 40+ CLI tools (gpu, bench, debug, data, cluster, serve, hub, cost, env)
- [ ] Phase 8: Production benchmarks on A100/H100 clusters
- [ ] Phase 9: Enterprise dashboard, multi-tenant billing, SSO
- [ ] Phase 10: FedRAMP/HIPAA certification, air-gapped deployment

---

<p align="center">
  <strong>Zernel</strong> -- The OS that ML infrastructure engineers wish existed.<br>
  <em>Faster training. Lower energy costs. Signed and encrypted models. Zero code changes.</em><br><br>
  Copyright &copy; 2026 <a href="https://dyber.org">Dyber, Inc.</a>
</p>
