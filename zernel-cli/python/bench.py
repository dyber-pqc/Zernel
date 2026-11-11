# Copyright (C) 2026 Dyber, Inc. Proprietary.
"""The measurements of `zernel bench`.

zernel starts this file as `python -c <this file> <test> [options]`.
Every figure printed is measured in this process, on the device named at
the top of the output. Nothing is estimated.

Exit codes tell zernel what was missing:
  3  PyTorch
  4  an NVIDIA GPU that PyTorch can use
  5  torchvision
"""
import argparse
import os
import statistics
import sys
import time

NO_TORCH = 3
NO_GPU = 4
NO_TORCHVISION = 5

try:
    import torch
except ImportError:
    sys.exit(NO_TORCH)


def say(text=""):
    print(text, flush=True)


def cpu_name():
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "processor"


def pick_device():
    """The device measured, and how to name it."""
    if torch.cuda.is_available():
        return torch.device("cuda"), "cuda ({})".format(torch.cuda.get_device_name(0))
    threads = torch.get_num_threads()
    return torch.device("cpu"), "cpu ({}, {} threads)".format(cpu_name(), threads)


def need_gpu():
    if not torch.cuda.is_available():
        sys.exit(NO_GPU)
    return torch.device("cuda")


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def repeat(step, device, seconds, at_least=3):
    """Runs step() for about `seconds`. Returns how often and how long."""
    step()
    sync(device)
    count = 0
    start = time.perf_counter()
    while True:
        step()
        count += 1
        if count >= at_least:
            sync(device)
            elapsed = time.perf_counter() - start
            if elapsed >= seconds:
                return count, elapsed


def flops_text(flops):
    if flops >= 1e12:
        return "{:.2f} TFLOPS".format(flops / 1e12)
    return "{:.1f} GFLOPS".format(flops / 1e9)


def header():
    device, name = pick_device()
    say("Device:  {}".format(name))
    say("PyTorch: {}".format(torch.__version__))
    return device


# ------------------------------------------------------------------ tests


def matmul(device, size, seconds):
    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)
    count, elapsed = repeat(lambda: torch.mm(a, b), device, seconds)
    flops = 2.0 * size**3 * count / elapsed
    return "{0} x {0} matrices: {1} ({2:.2f} ms per multiply, {3} multiplies)".format(
        size, flops_text(flops), elapsed / count * 1000, count
    )


def memory_copy(device, seconds):
    megabytes = 256
    values = megabytes * 1024 * 1024 // 4
    a = torch.zeros(values, dtype=torch.float32, device=device)
    count, elapsed = repeat(lambda: a.clone(), device, seconds)
    rate = values * 4 * count / elapsed / 1e9
    return "copying a {} MB tensor: {:.1f} GB/s ({} copies)".format(megabytes, rate, count)


def loader_kwargs(workers, device):
    kwargs = {"batch_size": 64, "num_workers": workers, "pin_memory": device.type == "cuda"}
    if workers > 0 and sys.platform.startswith("linux"):
        # The datasets here are made in this process. Forked workers see
        # them as they are; the other ways of starting a worker would have
        # to find this program again, and it has no file.
        kwargs["multiprocessing_context"] = "fork"
    return kwargs


def synthetic_loader(device, workers):
    from torch.utils.data import DataLoader, TensorDataset

    samples = 4096
    data = TensorDataset(
        torch.zeros(samples, 3, 64, 64), torch.zeros(samples, dtype=torch.long)
    )
    loader = DataLoader(data, **loader_kwargs(workers, device))
    start = time.perf_counter()
    for _ in loader:
        pass
    elapsed = time.perf_counter() - start
    return samples / elapsed


class Files(torch.utils.data.Dataset):
    """Every file under a folder. An item is the file read whole."""

    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with open(self.paths[index], "rb") as f:
            return len(f.read())


def files_under(path):
    if os.path.isfile(path):
        return [path]
    found = []
    for folder, _, names in os.walk(path):
        for name in names:
            full = os.path.join(folder, name)
            if os.path.isfile(full):
                found.append(full)
    found.sort()
    return found


def files_loader(device, paths, workers):
    from torch.utils.data import DataLoader

    loader = DataLoader(Files(paths), **loader_kwargs(workers, device))
    total = 0
    start = time.perf_counter()
    for sizes in loader:
        total += int(sizes.sum())
    elapsed = time.perf_counter() - start
    return len(paths) / elapsed, total / elapsed / 1e6


def train_step(device, seconds):
    width, batch = 4096, 256
    model = torch.nn.Linear(width, width).to(device)
    optimizer = torch.optim.Adam(model.parameters())
    x = torch.randn(batch, width, device=device)

    def step():
        loss = model(x).sum()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    count, elapsed = repeat(step, device, seconds)
    return "one layer of {0} x {0}, batch {1}: {2:.1f} ms per step ({3} steps)".format(
        width, batch, elapsed / count * 1000, count
    )


# --------------------------------------------------------------- commands


def suite(args):
    device = header()
    seconds = 1.0 if args.quick else 5.0
    say()
    say("[1/4] Matrix multiply")
    say("    " + matmul(device, 4096 if device.type == "cuda" else 1024, seconds))
    say()
    say("[2/4] Memory copy")
    say("    " + memory_copy(device, seconds))
    say()
    say("[3/4] DataLoader (4,096 samples of 3 x 64 x 64 held in memory, batch 64)")
    for workers in (0, 4):
        rate = synthetic_loader(device, workers)
        say("    {}: {:,.0f} samples/s".format(workers_text(workers), rate))
    say()
    say("[4/4] Training step")
    say("    " + train_step(device, seconds))


def gpu(args):
    device = need_gpu()
    header()
    say()
    for size in (1024, 2048, 4096, 8192):
        try:
            say("  " + matmul(device, size, 2.0))
        except torch.cuda.OutOfMemoryError:
            say("  {0} x {0} matrices: not enough free GPU memory".format(size))


def workers_text(count):
    return "1 worker" if count == 1 else "{} workers".format(count)


def worker_counts(asked):
    return sorted({0, 1, 2, 4, asked})


def dataloader(args):
    device = header()
    say()
    if args.path is None:
        say("4,096 samples of 3 x 64 x 64 held in memory, batch 64, one pass each:")
        for workers in worker_counts(args.workers):
            rate = synthetic_loader(device, workers)
            say("  {}: {:,.0f} samples/s".format(workers_text(workers), rate))
        return
    if not os.path.exists(args.path):
        sys.exit("path not found: {}".format(args.path))
    paths = files_under(args.path)
    if not paths:
        sys.exit("there are no files under {}".format(args.path))
    say("{:,} files under {}, each read whole, one pass each.".format(len(paths), args.path))
    say("Files are read, not decoded. After the first pass they come from memory,")
    say("not from the disk.")
    for workers in worker_counts(args.workers):
        files, megabytes = files_loader(device, paths, workers)
        say("  {}: {:,.0f} files/s, {:,.1f} MB/s".format(workers_text(workers), files, megabytes))


def memory(args):
    device = need_gpu()
    header()
    say()
    say("Time to get memory from the driver (PyTorch's own cache is emptied first):")
    for megabytes in (1, 10, 100, 1000):
        values = megabytes * 1024 * 1024 // 4
        times = []
        try:
            for _ in range(20):
                torch.cuda.empty_cache()
                sync(device)
                start = time.perf_counter()
                block = torch.empty(values, dtype=torch.float32, device=device)
                sync(device)
                times.append(time.perf_counter() - start)
                del block
        except torch.cuda.OutOfMemoryError:
            say("  {:>4} MB: not enough free GPU memory".format(megabytes))
            continue
        say(
            "  {:>4} MB: {:,.0f} microseconds (median of {})".format(
                megabytes, statistics.median(times) * 1e6, len(times)
            )
        )


def e2e(args):
    try:
        import torchvision
    except ImportError:
        sys.exit(NO_TORCHVISION)
    names = torchvision.models.list_models()
    if args.model not in names:
        sys.exit(
            "torchvision {} has no model named {}. It has, among others: {}.".format(
                torchvision.__version__, args.model, ", ".join(names[:8])
            )
        )
    device = header()
    say("Model:   {} (untrained weights), batch {}".format(args.model, args.batch))
    say()
    model = torchvision.models.get_model(args.model, weights=None).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    loss_of = torch.nn.CrossEntropyLoss()
    x = torch.randn(args.batch, 3, 224, 224, device=device)

    def step():
        out = model(x)
        target = torch.zeros(out.shape[0], dtype=torch.long, device=device)
        loss = loss_of(out, target)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    step()
    sync(device)
    start = time.perf_counter()
    for _ in range(args.iterations):
        step()
    sync(device)
    elapsed = time.perf_counter() - start
    say(
        "  {:.1f} images/s ({:.1f} ms per step, {} steps)".format(
            args.batch * args.iterations / elapsed,
            elapsed / args.iterations * 1000,
            args.iterations,
        )
    )


def main():
    parser = argparse.ArgumentParser(prog="zernel bench")
    tests = parser.add_subparsers(dest="test", required=True)
    p = tests.add_parser("suite")
    p.add_argument("--quick", action="store_true")
    p.set_defaults(run=suite)
    tests.add_parser("gpu").set_defaults(run=gpu)
    p = tests.add_parser("dataloader")
    p.add_argument("--path")
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(run=dataloader)
    tests.add_parser("memory").set_defaults(run=memory)
    p = tests.add_parser("e2e")
    p.add_argument("--model", default="resnet50")
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--batch", type=int, default=32)
    p.set_defaults(run=e2e)
    args = parser.parse_args()
    if getattr(args, "iterations", 1) < 1 or getattr(args, "batch", 1) < 1:
        sys.exit("--iterations and --batch must be at least 1")
    if getattr(args, "workers", 0) < 0:
        sys.exit("--workers cannot be negative")
    args.run(args)


main()
