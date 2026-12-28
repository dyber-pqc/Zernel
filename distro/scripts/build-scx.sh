#!/usr/bin/env bash
# Build scx_layered, the sched_ext scheduler Zernel's CPU policy runs on.
# Copyright (C) 2026 Dyber, Inc.
#
# Usage: build-scx.sh <output-dir> <cache-dir>
#
# Puts in <output-dir>:
#
#   scx_layered
#       From the sched-ext project's release named below (GPL-2.0-only),
#       built as its authors publish it, with the crate versions its
#       Cargo.lock names. Nothing in it is changed.
#   scx-<version>-source.tar.xz
#       The source it was built from: the release as downloaded, the crates
#       it was built with (cargo vendor), and this script. It goes beside
#       the image, so that whoever has the program can have its source.
#
# The release is named by version and SHA-256, and a download that does
# not match is refused. To move to a newer release: change the version,
# download the archive, read its licence and its notes on configuration
# changes again (zernel-scheduler/layers.json is read by it), and replace
# the checksum with the one you computed. Do not turn the check off.
#
# Requires: curl, sha256sum, tar, xz, cargo, clang 18 or later, and the
# headers of libelf, zlib and libzstd.
set -euo pipefail

OUT="${1:?usage: $0 <output-dir> <cache-dir>}"
CACHE="${2:?usage: $0 <output-dir> <cache-dir>}"

SCX_VERSION="1.1.5"
SCX_SHA256="9672727d186629cb5b291a1c48a5f2f16fae9ae127031cc0e7d7658a2b56434a"
SCX_URL="https://github.com/sched-ext/scx/archive/refs/tags/v${SCX_VERSION}.tar.gz"
SCX_ARCHIVE="scx-${SCX_VERSION}.tar.gz"

for cmd in curl sha256sum tar xz cargo clang; do
    if ! command -v "$cmd" > /dev/null; then
        echo "ERROR: ${cmd} not found."
        echo "Install: apt install curl coreutils tar xz-utils clang libelf-dev zlib1g-dev libzstd-dev libclang-dev"
        exit 1
    fi
done

mkdir -p "$OUT" "$CACHE"
OUT="$(cd "$OUT" && pwd)"
CACHE="$(cd "$CACHE" && pwd)"

# The release archive in the cache, downloaded if it is not there, and in
# either case used only if it is the file that was checked.
if [ -f "$CACHE/$SCX_ARCHIVE" ]; then
    have="$(sha256sum "$CACHE/$SCX_ARCHIVE" | cut -d' ' -f1)"
    [ "$have" = "$SCX_SHA256" ] || rm -f "$CACHE/$SCX_ARCHIVE"
fi
if [ ! -f "$CACHE/$SCX_ARCHIVE" ]; then
    echo "    downloading ${SCX_ARCHIVE}"
    curl --fail --silent --show-error --location --retry 3 --proto '=https' --tlsv1.2 \
        --output "$CACHE/$SCX_ARCHIVE.part" "$SCX_URL"
    have="$(sha256sum "$CACHE/$SCX_ARCHIVE.part" | cut -d' ' -f1)"
    if [ "$have" != "$SCX_SHA256" ]; then
        rm -f "$CACHE/$SCX_ARCHIVE.part"
        echo "ERROR: ${SCX_ARCHIVE} is not the file that was checked."
        echo "  expected SHA-256 ${SCX_SHA256}"
        echo "  received SHA-256 ${have}"
        exit 1
    fi
    mv "$CACHE/$SCX_ARCHIVE.part" "$CACHE/$SCX_ARCHIVE"
fi

# A fresh tree each time: the build must be of the release as it is.
WORK="$OUT/work"
rm -rf "$WORK"
mkdir -p "$WORK"
tar -xzf "$CACHE/$SCX_ARCHIVE" -C "$WORK"
SRC="$WORK/scx-${SCX_VERSION}"
[ -f "$SRC/Cargo.lock" ] || {
    echo "ERROR: the release has no Cargo.lock, so its crate versions are not fixed."
    exit 1
}

# The crates first, into the tree, and the build from them only: what is
# built is then exactly what the source archive holds.
echo "    fetching the crates scx ${SCX_VERSION} names"
mkdir -p "$SRC/.cargo"
(cd "$SRC" && cargo vendor --locked --quiet vendor > "$SRC/.cargo/config.toml")

echo "    building scx_layered ${SCX_VERSION}"
(cd "$SRC" && CARGO_TARGET_DIR="$WORK/target" cargo build --release --locked --offline -p scx_layered)
install -m 0755 "$WORK/target/release/scx_layered" "$OUT/scx_layered"
"$OUT/scx_layered" --version > /dev/null

# The program carries code of the crates it was built with, under their own
# licences (MIT, Apache-2.0 and others that allow it). Their notices go with
# the program: every licence file of every crate fetched above.
{
    echo "Licences of the Rust crates in scx_layered ${SCX_VERSION}, as each crate ships them."
    echo "The scx_layered program itself is under the GPL-2.0 (see copyright)."
    for crate in "$SRC"/vendor/*/; do
        files=("$crate"LICENSE* "$crate"LICENCE* "$crate"COPYING* "$crate"NOTICE*)
        echo
        echo "=================================================================="
        echo "$(basename "$crate")"
        echo "=================================================================="
        found=0
        for file in "${files[@]}"; do
            [ -f "$file" ] || continue
            found=1
            echo "--- $(basename "$file")"
            cat "$file"
        done
        if [ "$found" = 0 ]; then
            license="$(grep -m1 -E '^license *=' "$crate/Cargo.toml" || true)"
            echo "(no licence file in the crate; its Cargo.toml says: ${license:-nothing})"
        fi
    done
} > "$OUT/crate-licences.txt"

# The source: the tree as built, with the crates, and how it was built.
install -m 0644 "$0" "$SRC/zernel-build-scx.sh"
rm -f "$OUT"/scx-*-source.tar.xz
tar -C "$WORK" --sort=name --owner=0 --group=0 --numeric-owner \
    -cJf "$OUT/scx-${SCX_VERSION}-source.tar.xz" "scx-${SCX_VERSION}"
rm -rf "$WORK"

echo "    scx_layered ${SCX_VERSION}: $(du -h "$OUT/scx_layered" | cut -f1)," \
    "source $(du -h "$OUT/scx-${SCX_VERSION}-source.tar.xz" | cut -f1)"
