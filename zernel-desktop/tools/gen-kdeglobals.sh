#!/bin/sh
# Build the system-wide kdeglobals from a template and a color scheme.
# Usage: gen-kdeglobals.sh <template> <scheme.colors>   (writes to stdout)
#
# Plasma reads its active colors from the [Colors:*] and [WM] groups of
# kdeglobals, not from the scheme file named by ColorScheme=. Copying the
# groups in here makes the Zernel scheme the default for new users, with
# the .colors file as the single source of truth.
#
# The template must end with its [WM] group: the scheme's window manager
# colors are appended to that group, followed by the [Colors:*] groups.
set -eu

template=$1
scheme=$2

if [ "$(grep '^\[' "$template" | tail -n 1)" != "[WM]" ]; then
    echo "gen-kdeglobals: $template must end with its [WM] group" >&2
    exit 1
fi

cat "$template"
awk '/^\[/ { in_wm = ($0 == "[WM]"); next } in_wm && NF' "$scheme"
awk '/^\[/ { keep = ($0 ~ /^\[Colors:/); if (keep) print "" } keep && NF' "$scheme"
