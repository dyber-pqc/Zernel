#!/usr/bin/env bash
# Build the Zernel desktop Debian packages.
# Copyright (C) 2026 Dyber, Inc.
#
# Usage: ./build-debs.sh <output-dir>
#
# Produces, in <output-dir>:
#   fonts-titillium-web      display font: headings and the login screen
#   zernel-desktop-theme     color schemes, wallpaper, global theme, glass
#                            Plasma theme and window frame, Qt widget
#                            style (a Kvantum theme), icons
#   zernel-plasma-widgets    launcher, taskbar styles, window bar and
#                            window switcher, GPU monitor
#   zernel-desktop-settings  system-wide defaults
#
# fonts-selawik, which these packages need, is built separately because
# every Zernel image ships it (see distro/iso/build-iso.sh):
#   distro/scripts/build-deb.sh zernel-desktop/fonts/fonts-selawik <output-dir>
#
# Requires: dpkg-dev, debhelper, librsvg2-bin.
#
# Testing a rebuilt package on a machine that already ran the old one:
# every file in the package carries the date of the last debian/changelog
# entry, whenever it was built. KWin and Plasma keep a compiled copy of
# each QML file in ~/.cache/kwin/qmlcache and ~/.cache/plasmashell/qmlcache
# and trust it while the file's date is the same. So after installing a
# rebuild with changed QML and the same changelog entry, they go on
# running the old code. Remove those two folders and log in again, or add
# a changelog entry. A new release always has one, so upgrades are fine.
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
