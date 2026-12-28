# Configuration Reference

> Copyright (C) 2026 Dyber, Inc.

## Overview

Zernel components are configured via TOML files and environment variables.

## Scheduler Configuration

**File**: `/usr/share/zernel/scheduler/layers.json`, or
`/etc/zernel/scheduler/layers.json` when that exists.

The layers of Zernel's CPU scheduling policy, in scx_layered's format.
Check a changed file with `zernel-scheduler --check-config --layers FILE`.
See [scheduler.md](scheduler.md).

## zerneld Configuration

Currently configured via command-line flags and environment variables:

| Setting | Default | Description |
|---------|---------|-------------|
| Prometheus port | 9091 | `--metrics-port` (planned) |
| WebSocket port | 9092 | `--ws-port` (planned) |
| Push interval | 1000ms | `--push-interval` (planned) |
| Simulate mode | false | `--simulate` |

## CLI Configuration

### Project Config: `zernel.toml`

Created by `zernel init`, lives in the project root:

```toml
[project]
name = "my-project"
version = "0.1.0"

[training]
framework = "pytorch"   # pytorch, jax
gpus = "auto"            # auto, 0, "0,1,2,3"

[tracking]
enabled = true           # Enable experiment tracking
auto_log = true          # Auto-extract metrics from stdout
```

### Data Directory: `~/.zernel/`

```
~/.zernel/
  experiments/
    experiments.db      # SQLite experiment database
  models/
    registry.json       # Model registry index
    <model>/
      <tag>/            # Checkpoint files
```

## Environment Variables

| Variable | Default | Used By | Description |
|----------|---------|---------|-------------|
| `ZERNEL_LOG` | varies | All | Log level filter (e.g., `zernel=debug`) |
| `ZERNEL_SCHEDULER_LAYERS` | `/etc/zernel/scheduler/layers.json`, else `/usr/share/zernel/scheduler/layers.json` | Scheduler | Layers file |

## Kernel sysctl

**File**: `/etc/sysctl.d/99-zernel.conf`

See [kernel-config.md](kernel-config.md) for the full list of tuned parameters.

## Port Reference

| Port | Service | Protocol |
|------|---------|----------|
| 9091 | zerneld Prometheus metrics | HTTP |
| 9092 | zerneld WebSocket telemetry | WebSocket |
