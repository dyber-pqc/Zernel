# Copyright (C) 2026 Dyber, Inc. Proprietary.
"""What `zernel profile run` does around a script.

zernel starts this file as
  python -c <this file> <trace file> <script> [arguments of the script]
The script runs from start to end under PyTorch's profiler. Exit code 3
tells zernel that PyTorch is missing, and 1 that the script ended with an
error.
"""
import os
import runpy
import sys
import traceback

NO_TORCH = 3

try:
    import torch
except ImportError:
    sys.exit(NO_TORCH)


def say(text=""):
    print(text, flush=True)


def run_script(script, arguments):
    """Runs the script as if it had been started by itself. Returns its exit code."""
    sys.argv = [script] + arguments
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as stop:
        if stop.code is None:
            return 0
        if isinstance(stop.code, int):
            return stop.code
        print(stop.code, file=sys.stderr)
        return 1
    except BaseException:  # noqa: BLE001  (the script's error is shown, then the profile)
        traceback.print_exc()
        return 1
    return 0


def main():
    if len(sys.argv) < 3:
        sys.exit("usage: <trace file> <script> [arguments of the script]")
    trace_file, script, arguments = sys.argv[1], sys.argv[2], sys.argv[3:]

    from torch.profiler import ProfilerActivity, profile

    on_gpu = torch.cuda.is_available()
    activities = [ProfilerActivity.CPU]
    if on_gpu:
        activities.append(ProfilerActivity.CUDA)

    with profile(activities=activities, profile_memory=True, record_shapes=True) as prof:
        code = run_script(script, arguments)

    say()
    say("=" * 70)
    if on_gpu:
        say("Where the time went, by time on the GPU ({})".format(torch.cuda.get_device_name(0)))
        order = "cuda_time_total"
    else:
        say("Where the time went, by time on the processor (PyTorch finds no GPU)")
        order = "self_cpu_time_total"
    say("=" * 70)
    say(prof.key_averages().table(sort_by=order, row_limit=20))

    if on_gpu:
        say("GPU memory of this run:")
        say("  Most allocated: {:.2f} GB".format(torch.cuda.max_memory_allocated() / 1e9))
        say("  Most reserved:  {:.2f} GB".format(torch.cuda.max_memory_reserved() / 1e9))

    prof.export_chrome_trace(trace_file)
    say("Trace saved to {}".format(trace_file))
    say("Open it at https://ui.perfetto.dev or in a Chromium browser at chrome://tracing")
    if code != 0:
        say("The script ended with an error (exit code {}).".format(code))
        say("The profile covers the part that ran.")
        # Not the script's own code: 3 is how this program says that
        # PyTorch is missing, and a script may end with 3 as well.
        sys.exit(1)


main()
