# Copyright (C) 2026 Dyber, Inc. Proprietary.
"""What `zernel debug oom`, `checkpoint` and `nan` ask PyTorch.

zernel starts this file as `python -c <this file> <what> [arguments]`.
File names arrive as arguments. Exit codes tell zernel what was missing:
  3  PyTorch
  4  an NVIDIA GPU that PyTorch can use
"""
import os
import re
import runpy
import sys

NO_TORCH = 3
NO_GPU = 4

try:
    import torch
except ImportError:
    sys.exit(NO_TORCH)


def say(text=""):
    print(text, flush=True)


def gigabytes(count):
    return "{:.2f} GB".format(count / 1024**3)


def size(count):
    """A number of bytes in the unit that suits it."""
    if count < 1024:
        return "{} bytes".format(count)
    for unit, step in (("KB", 1024), ("MB", 1024**2)):
        if count < step * 1024:
            return "{:.1f} {}".format(count / step, unit)
    return gigabytes(count)


def what_pytorch_said(error):
    """The part of PyTorch's refusal that says what was in the way."""
    text = re.sub(r"\x1b\[[0-9;]*m", "", str(error)).strip()
    marker = "WeightsUnpickler error:"
    if marker in text:
        text = text.split(marker, 1)[1].strip()
    lines = text.splitlines()
    if not lines:
        return type(error).__name__
    # The first sentence names what was in the way. What follows it is
    # advice on loading the file in full, which is not done here.
    first = lines[0].strip()
    end = first.find(". ")
    return first if end < 0 else first[: end + 1]


def oom():
    """Free and total memory of every GPU, as the driver reports it."""
    if not torch.cuda.is_available():
        sys.exit(NO_GPU)
    for index in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(index)
        say(
            "GPU {} ({}): {} free of {}, {} in use by all programs".format(
                index,
                torch.cuda.get_device_name(index),
                gigabytes(free),
                gigabytes(total),
                gigabytes(total - free),
            )
        )


def describe(value):
    if torch.is_tensor(value):
        return "{} {}".format(str(value.dtype).replace("torch.", ""), list(value.shape))
    if isinstance(value, dict):
        tensors, numbers = count_tensors(value)
        if tensors:
            return "dict of {:,} entries ({:,} tensors, {:,} numbers in them)".format(
                len(value), tensors, numbers
            )
        return "dict of {:,} entries".format(len(value))
    if isinstance(value, (list, tuple)):
        return "{} of {:,} items".format(type(value).__name__, len(value))
    if isinstance(value, (int, float, bool, str)) and len(str(value)) <= 40:
        return "{} {!r}".format(type(value).__name__, value)
    return type(value).__name__


def count_tensors(value):
    """How many tensors are in a value, and how many numbers they hold."""
    if torch.is_tensor(value):
        return 1, value.numel()
    if isinstance(value, dict):
        items = value.values()
    elif isinstance(value, (list, tuple)):
        items = value
    else:
        return 0, 0
    tensors = numbers = 0
    for item in items:
        t, n = count_tensors(item)
        tensors += t
        numbers += n
    return tensors, numbers


def checkpoint(path):
    shown = 20
    try:
        # weights_only: tensors and plain values are read, and nothing in
        # the file is run. A checkpoint is a pickle, and loading a pickle
        # in full runs whatever its author put in it.
        loaded = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:  # noqa: BLE001  (PyTorch raises several kinds)
        say("This file could not be read as a checkpoint of tensors and plain values.")
        say("It was not loaded in full, because that would run code from the file.")
        say("PyTorch said: {}".format(what_pytorch_said(error)))
        sys.exit(1)

    say("Size on disk: {}".format(size(os.path.getsize(path))))
    if isinstance(loaded, dict):
        say("Holds: a dict of {:,} entries".format(len(loaded)))
        for key in list(loaded)[:shown]:
            say("  {}: {}".format(key, describe(loaded[key])))
        if len(loaded) > shown:
            say("  and {:,} more entries".format(len(loaded) - shown))
    else:
        say("Holds: {}".format(describe(loaded)))
    tensors, numbers = count_tensors(loaded)
    say("Tensors: {:,}, holding {:,} numbers".format(tensors, numbers))
    bad = count_bad(loaded)
    if bad == 1:
        say("1 of the tensors holds NaN or infinite values.")
    elif bad:
        say("{:,} of the tensors hold NaN or infinite values.".format(bad))
    elif tensors:
        say("No NaN or infinite values.")


def count_bad(value):
    """How many tensors hold a NaN or an infinity."""
    if torch.is_tensor(value):
        if value.is_floating_point() or value.is_complex():
            return 0 if bool(torch.isfinite(value).all()) else 1
        return 0
    if isinstance(value, dict):
        return sum(count_bad(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(count_bad(v) for v in value)
    return 0


def nan(script, arguments):
    """Runs a script with PyTorch's anomaly detection switched on."""
    torch.autograd.set_detect_anomaly(True)
    sys.argv = [script] + arguments
    sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
    try:
        runpy.run_path(script, run_name="__main__")
    except SystemExit as stop:
        if stop.code in (None, 0):
            return
        if not isinstance(stop.code, int):
            print(stop.code, file=sys.stderr)
        else:
            say("The script ended with exit code {}.".format(stop.code))
        # Not the script's own code: 3 and 4 are how this program says
        # what is missing, and a script may end with them as well.
        sys.exit(1)


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "oom":
        oom()
    elif what == "checkpoint" and len(sys.argv) == 3:
        checkpoint(sys.argv[2])
    elif what == "nan" and len(sys.argv) >= 3:
        nan(sys.argv[2], sys.argv[3:])
    else:
        sys.exit("usage: oom | checkpoint <file> | nan <script> [arguments]")


main()
