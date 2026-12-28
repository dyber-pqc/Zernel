# eBPF Observability Layer

> Copyright (C) 2026 Dyber, Inc.

## Overview

`zerneld` is the Zernel observability daemon. It loads eBPF probes into the kernel to instrument ML workloads in real time -- without any application code changes. Think `perf` but purpose-built for ML.

## Probe Architecture

```
+-------------------+    +-------------------+    +-------------------+
| gpu_mem.bpf.c     |    | cuda_trace.bpf.c  |    | nccl.bpf.c        |
| uprobe: libcuda   |    | uprobe: libcuda   |    | uprobe: libnccl   |
+--------+----------+    +--------+----------+    +--------+----------+
         |                         |                         |
         v                         v                         v
+--------+-------------------------+-------------------------+--------+
|                    BPF Ring Buffers                                   |
+--------+-------------------------+-------------------------+--------+
         |                         |                         |
         v                         v                         v
+--------+----------+    +--------+----------+    +--------+----------+
| GpuMemConsumer    |    | CudaTraceConsumer |    | NcclConsumer      |
+--------+----------+    +--------+----------+    +--------+----------+
         |                         |                         |
         +------------+------------+------------+------------+
                      |                         |
                      v                         v
              +-------+--------+    +-----------+-----------+
              | AggregatedMetrics|    | AlertEngine          |
              +-------+--------+    +-----------+-----------+
                      |
         +------------+------------+
         |                         |
         v                         v
+--------+----------+    +--------+----------+
| Prometheus HTTP   |    | WebSocket Server  |
| :9091/metrics     |    | :9092             |
+-------------------+    +-------------------+
         |                         |
         v                         v
  Grafana / Alertmanager     zernel watch (CLI)
```

## What Gets Instrumented

### GPU Memory (`zernel-gpumem`)
- Tracks CUDA memory allocation/deallocation via uprobes on `libcuda.so`
- Detects OOM conditions before they happen
- Reports per-process GPU memory high watermarks
- Detects memory fragmentation patterns

### CUDA Kernel Launch Latency (`zernel-cuda-trace`)
- Instruments `cuLaunchKernel` / `cudaLaunchKernel` via uprobes
- Measures time from Python call to actual kernel execution
- Identifies PCIe transfer bottlenecks
- Reports per-operation latency histograms (p50, p99)

### NCCL Collective Bottlenecks (`zernel-nccl`)
- Instruments `ncclAllReduce`, `ncclBroadcast`, etc.
- Measures collective duration across all ranks
- Identifies straggler GPUs/nodes
- Tracks ring buffer utilization

### Dataset I/O Pipeline (`zernel-dataload`)
- Instruments `io_uring` and `read` syscalls from DataLoader workers
- Measures dataset prefetch efficiency
- Identifies storage vs CPU preprocessing bottlenecks
- Tracks cache hit/miss for dataset shards

### Distributed Synchronization (`zernel-dist`)
- Instruments `futex` and `pthread_barrier` calls
- Measures rank synchronization overhead
- Detects gradient accumulation stragglers

## Prometheus Metrics Reference

All metrics are exposed at `http://localhost:9091/metrics`.

The first metric says where the others come from. Read it before the rest:

| `zernel_telemetry_source{source=...}` | What follows |
|---|---|
| `nvidia-smi` | GPU memory of this machine, read from `nvidia-smi`. `gpu_memory_peak_bytes` is the GPU's total memory, and `pid` is 0 |
| `simulator` | Invented figures. Only when `zerneld` was started with `--simulate` |
| `none` | No NVIDIA driver was found. No other series is exported |

The CUDA, NCCL and DataLoader series below are filled in only by the simulator. The eBPF probes that would measure them are in the source tree and are not part of the build ([ml-audit.md](ml-audit.md)).

```
# Where the figures come from
zernel_telemetry_source{source}

# GPU Memory
zernel_gpu_memory_used_bytes{pid, gpu_id}
zernel_gpu_memory_peak_bytes{pid, gpu_id}

# CUDA Kernel Latency
zernel_cuda_launch_latency_seconds{pid, quantile="0.5"}
zernel_cuda_launch_latency_seconds{pid, quantile="0.99"}
zernel_cuda_launch_latency_seconds_count{pid}

# NCCL Collectives
zernel_nccl_collective_duration_seconds{op, quantile="0.5"}
zernel_nccl_collective_duration_seconds{op, quantile="0.99"}

# DataLoader
zernel_dataloader_wait_seconds{pid, quantile="0.5"}
zernel_dataloader_wait_seconds{pid, quantile="0.99"}
```

## WebSocket Protocol

zerneld pushes JSON snapshots to connected clients at a configurable interval (default: 1s):

```json
{
  "source": "nvidia-smi",
  "gpu_utilization": [
    {"key": "0:0", "current_bytes": 4294967296, "peak_bytes": 25757220864}
  ],
  "cuda_latency_p50_us": 0.0,
  "cuda_latency_p99_us": 0.0,
  "nccl_allreduce_p50_ms": 0.0,
  "nccl_allreduce_p99_ms": 0.0,
  "dataloader_wait_p50_ms": 0.0,
  "last_update_ms": 1711800000000
}
```

`source` is `nvidia-smi`, `simulator` or `none`, as in the metrics. A reader must not present figures as measured unless it is `nvidia-smi`. With `nvidia-smi`, `gpu_utilization` holds memory: `current_bytes` in use and `peak_bytes` in total for each GPU. The five timings are 0 because nothing measures them; treat that as "not measured".

Connect with any WebSocket client:

```bash
websocat ws://localhost:9092
```

## Running zerneld

```bash
# On a machine with the NVIDIA driver: this machine's GPU memory
sudo zerneld

# Invented figures to develop against. Every output is labelled as simulated
zerneld --simulate

# More logging
ZERNEL_LOG=debug zerneld
```

`zerneld` never invents figures by itself. Started without `--simulate` on a machine with no NVIDIA driver, it reports `source="none"` and nothing else. The service `zerneld.service` is not started at all there: it has `ConditionPathExists=/usr/bin/nvidia-smi`, and starts by itself on the first boot after the driver is installed.

## Grafana Integration

Import the Zernel dashboard from `docs/grafana-dashboard.json` (coming soon) or create a Prometheus data source pointing to `http://127.0.0.1:9091` on the same machine. zerneld answers other machines only with a token: see [configuration.md](configuration.md#zerneld-configuration).

## Alert Configuration

Alerts are configured in the zerneld source. The default alert:

```
GPU OOM Warning: triggers when gpu_memory_used_pct > 95%
```

Custom alerts and webhook integrations are planned for Phase 5.
