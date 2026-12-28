#!/bin/sh
# Render a wallpaper package from its SVG source.
# Usage: render-wallpaper.sh <source-dir> <output-dir>
#
# <source-dir> holds lattice.svg and metadata.json. <output-dir> becomes a
# Plasma wallpaper package (metadata.json + contents/images/WIDTHxHEIGHT.png).
set -eu

src=$1
out=$2
sizes="1920x1080 2560x1440 3840x2160"

mkdir -p "$out/contents/images"
cp "$src/metadata.json" "$out/metadata.json"

for size in $sizes; do
    width=${size%x*}
    height=${size#*x}
    rsvg-convert --width "$width" --height "$height" \
        --output "$out/contents/images/$size.png" "$src/lattice.svg"
done
