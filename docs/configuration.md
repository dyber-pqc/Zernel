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

| Setting | Default | Flag | Environment |
|---------|---------|------|-------------|
| Address to listen on | 127.0.0.1 | `--listen` | `ZERNEL_LISTEN` |
| Token file | none | `--token-file` | `ZERNEL_TOKEN_FILE` |
| Prometheus port | 9091 | `--metrics-port` | `ZERNEL_METRICS_PORT` |
| WebSocket port | 9092 | `--ws-port` | `ZERNEL_WS_PORT` |
| Push interval | 1000 ms | `--push-interval-ms` | `ZERNEL_PUSH_INTERVAL_MS` |
| Simulate mode | off | `--simulate` | |

zerneld answers only this machine unless it is told otherwise, and programs
on this machine (ML Studio, `zernel watch`, `zernel doctor`, the
dashboard) need nothing more. To let other machines read the figures,
listen on another address with a token:

```bash
sudo install -m 600 /dev/null /etc/zernel/zerneld.token
openssl rand -hex 24 | sudo tee /etc/zernel/zerneld.token > /dev/null
sudo systemctl edit zerneld    # add, under [Service]:
#   Environment=ZERNEL_LISTEN=0.0.0.0
#   Environment=ZERNEL_TOKEN_FILE=/etc/zernel/zerneld.token
sudo zernel secure firewall allow 9091/tcp --from 10.0.0.0/8
```

zerneld refuses to start on an address other than 127.0.0.1 or ::1
without a token, and refuses a token file that other users can read or a
token shorter than 24 characters. Other machines then present the token as
`Authorization: Bearer <token>` (Prometheus: `authorization: { credentials_file: ... }`)
or as `?token=<token>`; without it they get 401. `/health` answers
everyone who can reach the port and says only that zerneld is up.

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
