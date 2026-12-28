#!/bin/bash
# Writes the login file for Zernel's apt repository into an image tree.
# Copyright (C) 2026 Dyber, Inc.
#
# Usage: write-apt-login.sh <password file> <image tree>
#
# The password is not in the zernel-archive package: a .deb stays in apt's
# download cache, which every user can read. The image gets the file
# directly, readable by root only, with the checksum zernel-archive's postrm
# compares before it takes the file out on purge. The password is read from
# its file and never printed.
set -euo pipefail

PASSFILE="$1"
ROOT="$2"
AUTH="$ROOT/etc/apt/auth.conf.d/zernel.conf"

[ -r "$PASSFILE" ] || { echo "ERROR: cannot read the password file" >&2; exit 1; }
install -d -m 0755 "$ROOT/etc/apt/auth.conf.d" "$ROOT/var/lib/zernel-archive"
(
    umask 077
    printf 'machine apt.dyber.org login zernel password %s\n' "$(cat "$PASSFILE")" > "$AUTH"
)
chmod 0600 "$AUTH"
md5sum < "$AUTH" | cut -d' ' -f1 > "$ROOT/var/lib/zernel-archive/zernel.conf.md5"
chmod 0644 "$ROOT/var/lib/zernel-archive/zernel.conf.md5"
echo "Wrote the login file for Zernel's repository (root only)."
