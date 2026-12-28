#!/usr/bin/env bash
# The scheduler benchmark: the same training job under five conditions.
# Copyright (C) 2026 Dyber, Inc. GPL-2.0
#
# Usage: run.sh <results-dir> [repetitions] [steps]
#
# Run it on a Zernel machine, from a desktop session or as a user with
# lingering on, so that `zernel run` gives the job a scope of its own
# (zernel sched status says). It needs sudo, to switch the policy and to
# install stress-ng, and PyTorch (zernel install pytorch). It leaves the
# policy on or off as it found it.
#
# Conditions, in a new random order in each repetition:
#   idle-kernel   nothing else running; the kernel's own scheduler
#   idle-zernel   nothing else running; Zernel's policy (its own cost)
#   busy-kernel   stress-ng on every CPU; the kernel's own scheduler
#   busy-nice     the same, stress-ng at nice 19. On a systemd machine nice
#                 only orders processes of one cgroup, and the load and the
#                 run are in different ones, so this changes little
#   busy-weight   the same, stress-ng in a scope of its own with
#                 CPUWeight=idle: the best a systemd machine offers today
#   busy-zernel   stress-ng on every CPU; Zernel's policy
#
# CONDITIONS="..." in the environment runs only those conditions.
#
# Each trial appends a line to <results-dir>/results.jsonl: what the job
# measured (train.py), how much work stress-ng got done in the same time,
# and the machine. summarize.py turns the file into a table.
set -euo pipefail

OUT="${1:?usage: $0 <results-dir> [repetitions] [steps]}"
REPS="${2:-3}"
STEPS="${3:-300}"
HERE="$(cd "$(dirname "$0")" && pwd)"
CPUS="$(nproc)"
CONDITIONS="${CONDITIONS:-idle-kernel idle-zernel busy-kernel busy-nice busy-weight busy-zernel}"

mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"

command -v zernel > /dev/null || { echo "zernel is not installed" >&2; exit 1; }
[ -e /sys/kernel/sched_ext/state ] || { echo "this kernel has no sched_ext" >&2; exit 1; }
command -v stress-ng > /dev/null || sudo apt-get install -y stress-ng > /dev/null
zernel sched status --json > "$OUT/sched-status.json"
grep -q '"run_scope": "possible"' "$OUT/sched-status.json" || {
    echo "zernel run cannot give runs a scope here: see zernel sched status" >&2
    exit 1
}

policy() {
    local want="$1"
    if [ "$want" = on ]; then
        sudo systemctl start zernel-scheduler.service
    else
        sudo systemctl stop zernel-scheduler.service
    fi
    for _ in $(seq 40); do
        local ops
        ops="$(cat /sys/kernel/sched_ext/root/ops 2> /dev/null || true)"
        if [ "$want" = on ] && [[ "$ops" == layered* ]]; then return 0; fi
        if [ "$want" = off ] && [ "$(cat /sys/kernel/sched_ext/state)" = disabled ]; then return 0; fi
        sleep 0.25
    done
    echo "the policy did not turn $want" >&2
    exit 1
}

# Leave the policy as it was found, also when a trial fails.
was=off
systemctl is-active -q zernel-scheduler.service && was=on
trap 'policy "$was"' EXIT

trial() {
    local condition="$1" rep="$2" stress_pid="" bogo="null" nice_level=0
    local job="$OUT/job-$condition-$rep.json" log="$OUT/log-$condition-$rep.txt"
    local yaml="$OUT/stress-$condition-$rep.yaml"

    case "$condition" in
        *-zernel) policy on ;;
        *) policy off ;;
    esac
    [ "$condition" = busy-nice ] && nice_level=19
    local wrap=()
    # A scope of the user's own service manager, beside the run's scopes,
    # whose CPU weight is the lowest there is (cpu.idle).
    [ "$condition" = busy-weight ] && wrap=(systemd-run --user --scope --quiet
        --collect -p CPUWeight=idle --)
    if [[ "$condition" == busy-* ]]; then
        nice -n "$nice_level" "${wrap[@]}" stress-ng --cpu "$CPUS" --cpu-method matrixprod \
            --timeout 3600 --metrics --yaml "$yaml" > /dev/null 2>&1 &
        stress_pid=$!
        sleep 3
    fi

    (cd "$HERE" && zernel run train.py --steps "$STEPS" --out "$job") > "$log" 2>&1

    if [ -n "$stress_pid" ]; then
        kill -INT "$stress_pid"
        wait "$stress_pid" || true
        bogo="$(grep -m1 'bogo-ops-per-second-real-time:' "$yaml" | awk '{print $2}')"
        bogo="${bogo:-null}"
    fi

    python3 - "$condition" "$rep" "$job" "$bogo" "$CPUS" >> "$OUT/results.jsonl" << 'PY'
import json, os, sys
condition, rep, job, bogo, cpus = sys.argv[1:6]
with open(job) as f:
    training = json.load(f)
print(json.dumps({
    "condition": condition,
    "rep": int(rep),
    "kernel": os.uname().release,
    "cpus": int(cpus),
    "training": training,
    "in_run_scope": "zernel-run-" in (training.get("cgroup") or ""),
    "background_bogo_ops_per_s": None if bogo == "null" else float(bogo),
}))
PY
    echo "  $condition: $(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['samples_per_s'], 'samples/s')" "$job")"
}

echo "Scheduler benchmark: $REPS repetitions of $STEPS steps, $CPUS CPUs, $(uname -r)"
for rep in $(seq "$REPS"); do
    echo "Repetition $rep"
    for condition in $(printf '%s\n' $CONDITIONS | shuf); do
        trial "$condition" "$rep"
    done
done
python3 "$HERE/summarize.py" "$OUT/results.jsonl" | tee "$OUT/summary.md"
