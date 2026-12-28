# Copyright (C) 2026 Dyber, Inc. GPL-2.0
"""Turns the results.jsonl of run.sh into a table in Markdown.

For each condition: the median of the repetitions, and the lowest and
highest in brackets, so that a difference smaller than the spread is seen
for what it is.
"""

import json
import statistics
import sys

ORDER = ["idle-kernel", "idle-zernel", "busy-kernel", "busy-nice", "busy-weight", "busy-zernel"]


def spread(values, digits=1):
    values = [v for v in values if v is not None]
    if not values:
        return "n/a"
    med = statistics.median(values)
    if len(values) == 1:
        return f"{med:.{digits}f}"
    return f"{med:.{digits}f} ({min(values):.{digits}f} to {max(values):.{digits}f})"


def main():
    rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
    if not rows:
        sys.exit("no results")
    by = {}
    for row in rows:
        by.setdefault(row["condition"], []).append(row)

    first = rows[0]
    print(f"Kernel {first['kernel']}, {first['cpus']} CPUs, "
          f"{max(len(trials) for trials in by.values())} repetitions of {first['training']['steps']} steps "
          f"(batch {first['training']['batch']}, {first['training']['workers']} loader workers, "
          f"{first['training']['threads']} training threads)")
    outside = [r for r in rows if not r["in_run_scope"]]
    if outside:
        print(f"\nWARNING: {len(outside)} trials ran outside a run scope, so the policy could not see them.")
    print()
    print("| Condition | Training, samples/s | Step p99, ms | Waited for a CPU, s | Background, bogo ops/s |")
    print("|---|---|---|---|---|")
    for condition in ORDER + sorted(set(by) - set(ORDER)):
        trials = by.get(condition)
        if not trials:
            continue
        t = [r["training"] for r in trials]
        print(f"| {condition} "
              f"| {spread([x['samples_per_s'] for x in t])} "
              f"| {spread([x['step_ms_p99'] for x in t])} "
              f"| {spread([x['cpu_wait_s'] for x in t], 2)} "
              f"| {spread([r['background_bogo_ops_per_s'] for r in trials], 0)} |")

    def median(condition, key):
        trials = by.get(condition) or []
        values = [r["training"][key] for r in trials]
        return statistics.median(values) if values else None

    base = median("idle-kernel", "samples_per_s")
    if base:
        print()
        for condition in ORDER[1:]:
            m = median(condition, "samples_per_s")
            if m:
                print(f"- {condition}: training at {100 * m / base:.0f}% of idle-kernel speed")


if __name__ == "__main__":
    main()
