#!/usr/bin/env bash
# Build the Zernel desktop Debian packages.
# Copyright (C) 2026 Dyber, Inc.
#
# Usage: ./build-debs.sh <output-dir>
#
# Produces, in <output-dir>:
#   fonts-titillium-web      display font: headings and the login screen
#   zernel-desktop-theme     color schemes, wallpaper, global theme, icons
#   zernel-plasma-widgets    Plasma widgets (GPU monitor)
#   zernel-desktop-settings  system-wide defaults
#
# fonts-selawik, which these packages need, is built separately because
# every Zernel image ships it (see distro/iso/build-iso.sh):
#   distro/scripts/build-deb.sh zernel-desktop/fonts/fonts-selawik <output-dir>
#
# Requires: dpkg-dev, debhelper, librsvg2-bin.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:?usage: $0 <output-dir>}"
BUILD_DEB="$HERE/../distro/scripts/build-deb.sh"

if ! command -v rsvg-convert > /dev/null; then
    echo "ERROR: rsvg-convert not found."
    echo "Install: apt install librsvg2-bin"
    exit 1
fi

bash "$BUILD_DEB" "$HERE/fonts/fonts-titillium-web" "$OUT"
bash "$BUILD_DEB" "$HERE" "$OUT" \
    --exclude=./fonts --exclude=./handoff --exclude=./tests --exclude=./build-debs.sh
