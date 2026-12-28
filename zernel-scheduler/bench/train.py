# Copyright (C) 2026 Dyber, Inc. GPL-2.0
"""A CPU training job for the scheduler benchmark (run.sh, docs/scheduler.md).

It trains a small convolutional network on the CPU, fed by DataLoader
worker processes that make every sample with some CPU work, the way image
decoding and augmentation do. The samples are random numbers: the job
measures the machine, not a model.

Run it with `zernel run train.py --steps N --out FILE`, so that it is in
the scope Zernel's scheduling policy matches. It prints a metrics line
every 20 steps, and writes what it measured to FILE as JSON:

  samples_per_s       samples trained per second, after the warm-up steps
  step_ms_p50/95/99   time per step, the median and the slow tail
  data_wait_s         time the training loop waited for the next batch
  cpu_wait_s          time at least one process of the run was ready to
                      run and waiting for a CPU, from the scope's
                      cpu.pressure (Linux pressure stall information);
                      null when the run has no cgroup of its own
"""

import argparse
import json
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


class Samples(Dataset):
    """Images of 3x64x64 made on demand, with CPU work for each."""

    def __len__(self):
        return 1 << 30

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(i)
        x = torch.rand(3, 96, 96, generator=g)
        # Stand-ins for decoding and augmentation: a blur, a crop, a flip.
        x = F.avg_pool2d(x.unsqueeze(0), 5, stride=1, padding=2).squeeze(0)
        top, left = int(i % 32), int((i // 32) % 32)
        x = x[:, top : top + 64, left : left + 64]
        if i % 2:
            x = x.flip(-1)
        x = (x - x.mean()) / (x.std() + 1e-6)
        return x, i % 10


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(3, 32, 3, padding=1)
        self.c2 = nn.Conv2d(32, 64, 3, padding=1)
        self.c3 = nn.Conv2d(64, 64, 3, padding=1)
        self.fc = nn.Linear(64 * 8 * 8, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.c1(x)), 2)
        x = F.max_pool2d(F.relu(self.c2(x)), 2)
        x = F.max_pool2d(F.relu(self.c3(x)), 2)
        return self.fc(x.flatten(1))


def own_cgroup():
    """The cgroup v2 folder of this process, or None."""
    try:
        with open("/proc/self/cgroup") as f:
            for line in f:
                if line.startswith("0::"):
                    path = "/sys/fs/cgroup" + line[3:].strip()
                    return path if os.path.isdir(path) else None
    except OSError:
        pass
    return None


def cpu_pressure_us(cgroup):
    """Microseconds some process of the cgroup waited for a CPU, so far."""
    if not cgroup:
        return None
    try:
        with open(os.path.join(cgroup, "cpu.pressure")) as f:
            for line in f:
                if line.startswith("some "):
                    return int(line.split("total=")[1].split()[0])
    except (OSError, IndexError, ValueError):
        pass
    return None


def percentile(values, p):
    values = sorted(values)
    k = (len(values) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    model = Net()
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    loader = DataLoader(
        Samples(),
        batch_size=args.batch,
        num_workers=args.workers,
        persistent_workers=True,
        prefetch_factor=4,
    )
    batches = iter(loader)
    cgroup = own_cgroup()

    step_times, data_wait = [], 0.0
    started = waited_at_start = None
    for step in range(args.warmup + args.steps):
        if step == args.warmup:
            started = time.perf_counter()
            waited_at_start = cpu_pressure_us(cgroup)
        t0 = time.perf_counter()
        x, y = next(batches)
        t1 = time.perf_counter()
        opt.zero_grad()
        loss = F.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        t2 = time.perf_counter()
        if step >= args.warmup:
            step_times.append((t2 - t0) * 1000)
            data_wait += t1 - t0
        if step >= args.warmup and (step - args.warmup + 1) % 20 == 0:
            done = step - args.warmup + 1
            rate = done * args.batch / (time.perf_counter() - started)
            print(f"step {done} loss {loss.item():.4f} samples_per_sec {rate:.1f}", flush=True)

    elapsed = time.perf_counter() - started
    waited_at_end = cpu_pressure_us(cgroup)
    cpu_wait = None
    if waited_at_start is not None and waited_at_end is not None:
        cpu_wait = (waited_at_end - waited_at_start) / 1e6

    result = {
        "steps": args.steps,
        "batch": args.batch,
        "workers": args.workers,
        "threads": args.threads,
        "elapsed_s": round(elapsed, 3),
        "samples_per_s": round(args.steps * args.batch / elapsed, 2),
        "step_ms_p50": round(percentile(step_times, 50), 2),
        "step_ms_p95": round(percentile(step_times, 95), 2),
        "step_ms_p99": round(percentile(step_times, 99), 2),
        "data_wait_s": round(data_wait, 3),
        "cpu_wait_s": None if cpu_wait is None else round(cpu_wait, 3),
        "cgroup": cgroup,
    }
    with open(args.out, "w") as f:
        json.dump(result, f)
    print(f"samples_per_sec {result['samples_per_s']}", flush=True)


if __name__ == "__main__":
    main()
