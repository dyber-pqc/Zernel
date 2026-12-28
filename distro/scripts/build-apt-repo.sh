#!/usr/bin/env bash
# Build Zernel's apt repository from the packages of an image build, and sign it.
# Copyright (C) 2026 Dyber, Inc.
#
# Usage: build-apt-repo.sh <debs-dir> <out-dir> <secrets-dir> [zernel]
#
#   <debs-dir>     the .deb files of a build (config/packages.chroot)
#   <out-dir>      made here, and must not exist or be empty: pool/ and
#                  dists/preview/ with Packages, Release, InRelease,
#                  Release.gpg and InRelease.zernel-sig. Uploaded as it is.
#   <secrets-dir>  zernel-archive-signing-key.asc and pqc-home/, kept outside
#                  the repository (distro/zernel-archive/README.md)
#   [zernel]       the zernel program that signs with ML-DSA (default: zernel)
#
# The index is signed twice: with the Ed25519 key apt checks (InRelease,
# Release.gpg), and with ML-DSA-65 (InRelease.zernel-sig), which each
# Zernel machine checks after an update. Both are checked here against the
# public keys in distro/zernel-archive/keys before the script ends.
#
# VSCodium's own package is left out: VSCodium's repository serves it.
#
# Requires: apt-ftparchive (apt-utils), gpg, sqv, gzip, xz.
set -euo pipefail

DEBS="$(cd "${1:?usage: $0 <debs-dir> <out-dir> <secrets-dir> [zernel]}" && pwd)"
OUT="${2:?usage: $0 <debs-dir> <out-dir> <secrets-dir> [zernel]}"
SECRETS="$(cd "${3:?usage: $0 <debs-dir> <out-dir> <secrets-dir> [zernel]}" && pwd)"
ZERNEL="${4:-zernel}"
HERE="$(cd "$(dirname "$0")" && pwd)"
KEYS="$HERE/../zernel-archive/keys"

SUITE=preview
COMPONENT=main
ARCH=amd64

fail() {
    echo "ERROR: $*" >&2
    exit 1
}

for cmd in apt-ftparchive gpg sqv gzip xz "$ZERNEL"; do
    command -v "$cmd" > /dev/null || fail "$cmd not found"
done
[ -r "$SECRETS/zernel-archive-signing-key.asc" ] || fail "no Ed25519 signing key in $SECRETS"
[ -r "$SECRETS/pqc-home/.zernel/pqc/zernel-apt.key.pem" ] || fail "no ML-DSA signing key in $SECRETS/pqc-home"
if [ -e "$OUT" ] && [ -n "$(ls -A "$OUT")" ]; then
    fail "$OUT exists and is not empty"
fi

mkdir -p "$OUT/pool/$COMPONENT" "$OUT/dists/$SUITE/$COMPONENT/binary-$ARCH"
OUT="$(cd "$OUT" && pwd)"

count=0
for deb in "$DEBS"/*.deb; do
    [ -e "$deb" ] || fail "no packages in $DEBS"
    name="$(dpkg-deb -f "$deb" Package)"
    case "$name" in
        codium | *-dbgsym) continue ;;
    esac
    cp "$deb" "$OUT/pool/$COMPONENT/"
    count=$((count + 1))
done
[ "$count" -gt 0 ] || fail "no Zernel packages in $DEBS"

cd "$OUT"
LIST="dists/$SUITE/$COMPONENT/binary-$ARCH/Packages"
apt-ftparchive packages "pool/$COMPONENT" > "$LIST"
gzip -9 -k -n "$LIST"
xz -k "$LIST"

apt-ftparchive \
    -o APT::FTPArchive::Release::Origin=Zernel \
    -o APT::FTPArchive::Release::Label=Zernel \
    -o APT::FTPArchive::Release::Suite="$SUITE" \
    -o APT::FTPArchive::Release::Codename="$SUITE" \
    -o APT::FTPArchive::Release::Architectures="$ARCH" \
    -o APT::FTPArchive::Release::Components="$COMPONENT" \
    -o APT::FTPArchive::Release::Description="Zernel packages, preview" \
    release "dists/$SUITE" > "$OUT/Release.new"
mv "$OUT/Release.new" "dists/$SUITE/Release"

# The Ed25519 signatures apt checks. The key goes into a keyring that lives
# only as long as this script.
GNUPGHOME="$(mktemp -d)"
export GNUPGHOME
trap 'rm -rf "$GNUPGHOME"' EXIT
gpg --batch --quiet --import "$SECRETS/zernel-archive-signing-key.asc"
gpg --batch --yes --pinentry-mode loopback --passphrase "" --digest-algo SHA512 \
    --clearsign -o "dists/$SUITE/InRelease" "dists/$SUITE/Release"
gpg --batch --yes --pinentry-mode loopback --passphrase "" --digest-algo SHA512 \
    --armor --detach-sign -o "dists/$SUITE/Release.gpg" "dists/$SUITE/Release"

# The same index signed with ML-DSA-65, which each machine checks after an
# update (distro/zernel-archive/lib/check-mldsa).
HOME="$SECRETS/pqc-home" "$ZERNEL" pqc sign --key zernel-apt "dists/$SUITE/InRelease" > /dev/null

# Both signatures must hold against the public keys the machines have.
# sqv writes what it checked to a file that must not exist yet.
sqv --keyring "$KEYS/zernel-archive-keyring.pgp" --cleartext --output "$GNUPGHOME/checked" "dists/$SUITE/InRelease" > /dev/null ||
    fail "the Ed25519 signature of InRelease does not hold against distro/zernel-archive/keys"
sqv --keyring "$KEYS/zernel-archive-keyring.pgp" --signature-file "dists/$SUITE/Release.gpg" "dists/$SUITE/Release" > /dev/null ||
    fail "the Ed25519 signature of Release does not hold"
HOME="$(mktemp -d)" "$ZERNEL" pqc verify "dists/$SUITE/InRelease" --pub "$KEYS/zernel-apt-mldsa.pub.pem" > /dev/null ||
    fail "the ML-DSA signature of InRelease does not hold against distro/zernel-archive/keys"

echo "Repository in $OUT: $count packages, suite $SUITE, signed with Ed25519 and ML-DSA-65"
sed -n 's/^Package: /  /p' "$LIST" | sort | tr '\n' ' '
echo
