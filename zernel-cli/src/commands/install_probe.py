"""Which ML tools a Python environment holds. Part of `zernel install`.

Takes one argument: a JSON list of {"name", "modules", "dists"}.
Prints one JSON object. Nothing is imported: modules are only looked up.
"""

import importlib.metadata
import importlib.util
import json
import platform
import sys


def has(module):
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def version_of(dists):
    for dist in dists:
        try:
            return importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def main():
    found = {}
    for tool in json.loads(sys.argv[1]):
        installed = all(has(module) for module in tool["modules"])
        found[tool["name"]] = {
            "installed": installed,
            "version": version_of(tool["dists"]) if installed else None,
        }
    json.dump(
        {"python": platform.python_version(), "prefix": sys.prefix, "tools": found},
        sys.stdout,
    )


main()
