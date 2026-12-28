# Zernel's CPU scheduling policy

> Copyright (C) 2026 Dyber, Inc.

When the machine is busy, the processes of a training run started with
`zernel run` get the CPU first, and the rest of the machine keeps a share
of it. That is the whole policy. It is off until someone switches it on.

```
zernel sched status     whether it is on, and whether this kernel can run it
zernel sched on         switch it on, now and at every start
zernel sched off        switch it off
```

`on` and `off` ask for an administrator's password, as `systemctl` does.

## How it works

The policy is not a scheduler of Zernel's own. It is a set of layers for
**scx_layered**, a scheduler of the [sched-ext project](https://github.com/sched-ext/scx)
(GPL-2.0, from Meta), loaded into the kernel through **sched_ext**, the
kernel's way of letting a BPF program decide which process runs where.

- `zernel-scx-layered` installs scx_layered in `/usr/libexec/zernel`, built
  unchanged from the release named in `distro/scripts/build-scx.sh`. Its
  source, with the Rust crates it was built with, is published beside each
  image as `scx-<version>-source.tar.xz`.
- `zernel-scheduler` is the service (`zernel-scheduler.service`, not
  enabled when installed). Its program checks that the kernel has
  sched_ext, that no other sched_ext scheduler is running and that the
  layers are well formed, and then becomes scx_layered with the layers.
- `zernel run` starts each run in a systemd scope of its own, named
  `zernel-run-<experiment>`, which holds the script and every process it
  starts, such as DataLoader workers. That name is what the policy matches.

The layers, in `/usr/share/zernel/scheduler/layers.json`:

| Layer | Who | What it gets |
|---|---|---|
| training | every process in a `zernel-run-*.scope` | up to three quarters of the CPUs as its own, kept near each other; takes a CPU from the last layer when none is idle; holds nothing when no run is going |
| desktop | the desktop session (Plasma runs its parts in `session.slice`) | takes a CPU from the last layer when none is idle, never from training, so the screen keeps answering |
| everything else | every other process | the CPUs the layers above do not use |

To change them for one machine, copy the file to
`/etc/zernel/scheduler/layers.json`, edit it, check it with
`zernel-scheduler --check-config`, and restart the service. The format is
scx_layered's: `scx_layered --help` describes every setting. Match cgroups
with `CgroupRegex` or `CgroupPrefix`: scx_layered 1.1.5 accepts
`CgroupContains` but never matches it, and `zernel-scheduler --check-config`
refuses it.

## What it needs

- **A kernel with sched_ext** (`CONFIG_SCHED_CLASS_EXT`). Zernel's images
  run the base distribution's signed kernel from trixie-backports (7.3 or
  later) for this, because the release's own 6.12 kernel was built without
  it. Secure Boot works with it as with the release kernel.
  `distro/kernel/zernel-kernel.pref` keeps the kernel, and only the
  kernel, on that track.
- **Runs in a scope.** `zernel run` gives a run its scope when the user's
  systemd service manager is there and the scope cannot end before the
  run would have:
  - in a desktop session, always;
  - over SSH, only for a user with lingering on (`loginctl enable-linger`).
    Without lingering the service manager stops shortly after the last
    login ends, and a run left going in tmux or under nohup would stop
    with it, so such a run gets no scope and `zernel run` says so;
  - in a container, under `sudo`, or without systemd, never.
  Runs started on another machine with `zernel run --on` are not given a
  scope there yet.

A run records what scheduled it, `cpu_scheduler` in its `context.json`:
`zernel` when the policy was on and the run had a scope, `kernel`
otherwise.

## When something goes wrong

A sched_ext scheduler cannot take the machine down with it: if
scx_layered stops, crashes, or leaves a process waiting too long, the
kernel throws it out and its own scheduler takes over again at once. The
service restarts it at most three times in two minutes and then stays off.
`journalctl -u zernel-scheduler` says why.

## What was measured

`zernel-scheduler/bench` holds the benchmark: one CPU training job (a
small network on the CPU, fed by DataLoader workers doing image-like work)
started with `zernel run`, with nothing else running and with `stress-ng`
on every CPU. It reports training speed, the slow tail of step times, how
long the run waited for a CPU (from the scope's pressure stall
information), and how much work the background got done meanwhile.
`run.sh` runs the conditions in a new random order in each repetition;
`summarize.py` makes the tables below.

**Machine:** a virtual machine with 8 virtual CPUs and 16 GB of memory
(KVM, on an Intel Core Ultra 9 285), the Zernel desktop image of build
20261214T010513Z with these layers, kernel 7.3.4, PyTorch 2.15.0 (CPU),
300 steps of batch 64 with 4 loader workers and 4 training threads, 5
repetitions. Medians, with the lowest and highest in brackets.

First series (December 27, 2026):

| Condition | Training, samples/s | Share of idle speed | Step time, 99th percentile | Waited for a CPU | Background, stress-ng bogo ops/s |
|---|---|---|---|---|---|
| idle, kernel's scheduler | 756 (684 to 782) | 100% | 121 ms | 0.00 s | |
| idle, the policy on | 730 (568 to 791) | 97% | 114 ms | 0.01 s | |
| busy, kernel's scheduler | 168 (152 to 188) | 22% | 915 ms | 45 s | 13,787 |
| busy, background at nice 19 | 179 (165 to 186) | 24% | 516 ms | 43 s | 14,079 |
| busy, the policy on | 717 (668 to 735) | 95% | 107 ms | 0.03 s | 10,233 |

Nice did little because on a systemd machine nice only orders processes
of one cgroup, and the background and the run were in different ones. The
best a systemd machine offers today is to put the background in a scope
with `CPUWeight=idle`. Second series, the same day, with that condition:

| Condition | Training, samples/s | Share of idle speed | Step time, 99th percentile | Waited for a CPU | Background, stress-ng bogo ops/s |
|---|---|---|---|---|---|
| idle, kernel's scheduler | 752 (749 to 797) | 100% | 110 ms | 0.00 s | |
| busy, kernel's scheduler | 178 (169 to 184) | 24% | 490 ms | 46 s | 14,263 |
| busy, background with `CPUWeight=idle` | 691 (639 to 722) | 92% | 139 ms | 0.68 s | 10,453 |
| busy, the policy on | 735 (705 to 755) | 98% | 108 ms | 0.03 s | 10,258 |

The image of build 20261227T213048Z ships these layers. On it (kernel
7.3.8, the same virtual machine, 2 repetitions), the busy machine gave
189 samples/s under the kernel's own scheduler and 717 with the policy
on.

What this shows, and no more:

- With every CPU busy, the kernel's own scheduler left this job a quarter
  of its speed. With the policy on it kept 95 to 98% of it, and its step
  times stayed as even as on an idle machine.
- Marking the background `CPUWeight=idle` by hand comes close (92%), with
  a longer tail of slow steps. What the policy adds is that nothing else
  has to be marked: every `zernel run` is given the CPU first, whoever
  started the other work.
- The background kept about three quarters of the work it got done
  without the policy, in both cases.
- On an idle machine the policy cost nothing measurable here (97%, inside
  the spread between repetitions).

One job, one virtual machine, a synthetic background. It says nothing yet
about GPU training (where the CPU feeds the GPU), real background work,
other processors, or machines with several NUMA nodes.

## What it does not do

- It knows nothing about GPUs. It does not detect phases of training,
  change GPU clocks or power, or read GPU use.
- It has been measured on CPU training only, in a virtual machine. Not on a
  GPU machine, not on a machine with more than one NUMA node, and not on
  processors with performance and efficiency cores, where it does nothing
  special.
- Training across several machines is not part of it.

## Before this

Earlier builds shipped a `zernel-scheduler` that was enabled at boot but
had never run as a sched_ext scheduler: the image's kernel had no
sched_ext and the BPF part was not built. On a machine with an NVIDIA
driver it would also have set GPU clocks and capped every CPU at 1.2 GHz.
It was removed. An update from such a build switches the service off.
