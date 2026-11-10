#!/usr/bin/env bash
# Build one Debian source directory into binary packages.
# Copyright (C) 2026 Dyber, Inc.
#
# Usage: build-deb.sh <source-dir> <output-dir> [tar options...]
#
# The source is copied to a scratch directory first, so the repository
# stays clean and can be read-only. Extra arguments are passed to tar when
# copying, for example --exclude=./fonts.
#
# Requires: dpkg-dev, debhelper.
set -euo pipefail

SRC="$(cd "${1:?usage: $0 <source-dir> <output-dir> [tar options...]}" && pwd)"
OUT="${2:?usage: $0 <source-dir> <output-dir> [tar options...]}"
shift 2

for cmd in dpkg-buildpackage dh; do
    if ! command -v "$cmd" > /dev/null; then
        echo "ERROR: ${cmd} not found."
        echo "Install: apt install dpkg-dev debhelper"
        exit 1
    fi
done

mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
NAME="$(sed -n 's/^Source: //p' "$SRC/debian/control")"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

echo "  Building ${NAME}..."
mkdir -p "$WORK/src"
tar -C "$SRC" "$@" -cf - . | tar -C "$WORK/src" -xf -

# A checkout on a Windows filesystem marks every file executable, and
# debhelper would then try to run its own config files. Reset the modes.
find "$WORK/src" -type f -exec chmod 0644 {} +
chmod 0755 "$WORK/src/debian/rules"

(cd "$WORK/src" && dpkg-buildpackage --build=binary --no-sign > "$WORK/build.log" 2>&1) || {
    cat "$WORK/build.log"
    echo "ERROR: building ${NAME} failed."
    exit 1
}

for deb in "$WORK"/*.deb; do
    cp "$deb" "$OUT/"
    echo "    $(basename "$deb")"
done
