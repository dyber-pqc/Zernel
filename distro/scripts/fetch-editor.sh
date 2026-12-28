#!/usr/bin/env bash
# Fetch the editor behind Zernel ML Studio and the add-ons that ship with it.
# Copyright (C) 2026 Dyber, Inc.
#
# Usage: fetch-editor.sh <output-dir> <cache-dir>
#
# Puts two packages in <output-dir>:
#
#   codium_<version>_amd64.deb
#       VSCodium, as its project publishes it (MIT). Not changed.
#   zernel-editor-addons_<version>_amd64.deb
#       The Python and Jupyter extensions, as their authors publish them
#       on the Open VSX registry (MIT), unpacked where the editor finds
#       them for every user. Not changed.
#
# Everything is named by version and SHA-256 below, and a file that does
# not match is refused. Nothing here runs what it downloads.
#
# To move to a newer release of one of them: change its version, download
# the file, read its licence again, and replace the checksum with the one
# you computed. Do not turn the check off. When VSCodium changes, also
# check that its launcher is still com.visualstudio.CodeOSS.desktop, which
# zernel-ml-studio replaces (zernel-desktop/apps/ml-studio/debian).
#
# Requires: curl, sha256sum, unzip, dpkg-deb.
set -euo pipefail

OUT="${1:?usage: $0 <output-dir> <cache-dir>}"
CACHE="${2:?usage: $0 <output-dir> <cache-dir>}"

VSCODIUM_VERSION="1.143.17232"
VSCODIUM_SHA256="988330df203f4d2dbfb9ee0052a0356a27af7c0a2a7ff606424c531ae4a7b538"
VSCODIUM_URL="https://github.com/VSCodium/vscodium/releases/download/${VSCODIUM_VERSION}/codium_${VSCODIUM_VERSION}_amd64.deb"

ADDONS_VERSION="0.1.0"
# Made by an image build, the package carries that build in its version, as
# every Zernel package does (distro/scripts/build-deb.sh): a newer build is
# then an update of it.
if [ -n "${ZERNEL_BUILD_ID:-}" ]; then
    ADDONS_VERSION="${ADDONS_VERSION}+${ZERNEL_BUILD_ID}"
fi
# publisher  name  version  platform (- for every platform)  SHA-256
ADDONS="
ms-python  python            2026.4.0  -          232aeafb01f069824fdd92d3e628c1c442bbcfa1d3cc945ff97076340bb2b4a6
ms-python  debugpy           2026.6.0  linux-x64  c7744af4bf72978f5792624a71c80e2b622a1118574fada3a903d70ac03d5bca
ms-toolsai jupyter           2025.9.1  -          110660656944c4ab0ff687db488c2e8c59c67ec121dcf09bcaa54b6edd9ce71f
ms-toolsai jupyter-renderers 1.3.0     -          d09f6c517a8090a932bb4e2c31bcb2de34ddb2a71133477f6c47f28f36eb76ae
"

for cmd in curl sha256sum unzip dpkg-deb; do
    if ! command -v "$cmd" > /dev/null; then
        echo "ERROR: ${cmd} not found."
        echo "Install: apt install curl coreutils unzip dpkg"
        exit 1
    fi
done

mkdir -p "$OUT" "$CACHE"
OUT="$(cd "$OUT" && pwd)"
CACHE="$(cd "$CACHE" && pwd)"

# fetch <url> <file name> <sha256>: the file in the cache, downloaded if it
# is not there, and in either case only if it is the file that was checked.
fetch() {
    local url="$1" name="$2" want="$3" have
    if [ -f "$CACHE/$name" ]; then
        have="$(sha256sum "$CACHE/$name" | cut -d' ' -f1)"
        [ "$have" = "$want" ] || rm -f "$CACHE/$name"
    fi
    if [ ! -f "$CACHE/$name" ]; then
        echo "    downloading ${name}"
        curl --fail --silent --show-error --location --retry 3 --proto '=https' --tlsv1.2 \
            --output "$CACHE/$name.part" "$url"
        have="$(sha256sum "$CACHE/$name.part" | cut -d' ' -f1)"
        if [ "$have" != "$want" ]; then
            rm -f "$CACHE/$name.part"
            echo "ERROR: ${name} is not the file that was checked."
            echo "  expected SHA-256 ${want}"
            echo "  received SHA-256 ${have}"
            exit 1
        fi
        mv "$CACHE/$name.part" "$CACHE/$name"
    fi
}

echo "  Fetching VSCodium ${VSCODIUM_VERSION}..."
fetch "$VSCODIUM_URL" "codium_${VSCODIUM_VERSION}_amd64.deb" "$VSCODIUM_SHA256"
cp "$CACHE/codium_${VSCODIUM_VERSION}_amd64.deb" "$OUT/"
echo "    codium_${VSCODIUM_VERSION}_amd64.deb"

echo "  Building zernel-editor-addons..."
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
EXTENSIONS="$STAGE/pkg/usr/share/codium/resources/app/extensions"
DOC="$STAGE/pkg/usr/share/doc/zernel-editor-addons"
mkdir -p "$EXTENSIONS" "$DOC" "$STAGE/pkg/DEBIAN"

{
    echo "Format: https://www.debian.org/doc/packaging-manuals/copyright-format/1.0/"
    echo "Upstream-Name: Editor add-ons for Zernel ML Studio"
    echo "Comment: Extensions for a VS Code compatible editor, unpacked and not"
    echo " changed, as published by their authors on https://open-vsx.org. The"
    echo " licence of each, and the notices of what it includes, are the files"
    echo " LICENSE.txt and ThirdPartyNotices-Repository.txt in its folder under"
    echo " /usr/share/codium/resources/app/extensions."
} > "$DOC/copyright"

LISTED=""
while read -r publisher name version platform sha256; do
    [ -n "$publisher" ] || continue
    if [ "$platform" = "-" ]; then
        file="${publisher}.${name}-${version}.vsix"
        url="https://open-vsx.org/api/${publisher}/${name}/${version}/file/${file}"
    else
        file="${publisher}.${name}-${version}@${platform}.vsix"
        url="https://open-vsx.org/api/${publisher}/${name}/${platform}/${version}/file/${file}"
    fi
    fetch "$url" "$file" "$sha256"

    # A .vsix is a zip archive with the extension under extension/.
    unpacked="$STAGE/unpack/${publisher}.${name}"
    mkdir -p "$unpacked"
    unzip -q "$CACHE/$file" 'extension/*' -d "$unpacked"
    [ -f "$unpacked/extension/package.json" ] || {
        echo "ERROR: ${file} holds no extension."
        exit 1
    }
    [ -f "$unpacked/extension/LICENSE.txt" ] || {
        echo "ERROR: ${file} carries no licence file, so it is not passed on."
        exit 1
    }
    mv "$unpacked/extension" "$EXTENSIONS/${publisher}.${name}"
    {
        echo
        echo "Files: usr/share/codium/resources/app/extensions/${publisher}.${name}/*"
        echo "Copyright: Microsoft Corporation and contributors"
        echo "License: MIT"
        echo "Comment: ${publisher}.${name} ${version}, from ${url}"
        echo " SHA-256 ${sha256}"
    } >> "$DOC/copyright"
    LISTED="${LISTED}  ${publisher}.${name} ${version}\n"
    echo "    ${publisher}.${name} ${version}"
done <<< "$ADDONS"

{
    echo
    echo "License: MIT"
    echo " Permission is hereby granted, free of charge, to any person obtaining a copy"
    echo " of this software and associated documentation files (the \"Software\"), to deal"
    echo " in the Software without restriction, including without limitation the rights"
    echo " to use, copy, modify, merge, publish, distribute, sublicense, and/or sell"
    echo " copies of the Software, and to permit persons to whom the Software is"
    echo " furnished to do so, subject to the following conditions:"
    echo " ."
    echo " The above copyright notice and this permission notice shall be included in all"
    echo " copies or substantial portions of the Software."
    echo " ."
    echo " THE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR"
    echo " IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,"
    echo " FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE"
    echo " AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER"
    echo " LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,"
    echo " OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE"
    echo " SOFTWARE."
} >> "$DOC/copyright"

# Everyone may read the files. What the archives marked as programs stays so.
chmod -R u=rwX,go=rX "$STAGE/pkg"

# The Python Debugger keeps the addresses of its running debug adapters in
# a folder inside its own extension folder, and does not start when it
# cannot make that folder. Installed for every user, its extension folder
# belongs to root, so the folder is made here: empty, and open to all the
# way /tmp is (sticky, so a user removes only files of their own). No file
# of the extension is changed.
DEBUGPY="$EXTENSIONS/ms-python.debugpy"
[ -d "$DEBUGPY" ] || { echo "ERROR: the Python Debugger was not unpacked to $DEBUGPY" >&2; exit 1; }
mkdir -p "$DEBUGPY/.noConfigDebugAdapterEndpoints"
chmod 1777 "$DEBUGPY/.noConfigDebugAdapterEndpoints"

SIZE="$(du -sk "$STAGE/pkg/usr" | cut -f1)"
cat > "$STAGE/pkg/DEBIAN/control" << EOF
Package: zernel-editor-addons
Version: ${ADDONS_VERSION}
Architecture: amd64
Maintainer: "Dyber, Inc." <engineering@dyber.org>
Section: devel
Priority: optional
Installed-Size: ${SIZE}
Depends: codium
Recommends: python3, python3-ipykernel
Homepage: https://dyber.org
Description: Python and notebook support for Zernel ML Studio
 The Python, Python Debugger, Jupyter and Jupyter Notebook Renderers
 extensions for the VSCodium editor, installed for every user of the
 machine. They are the files their authors publish on the Open VSX
 registry under the MIT licence, unpacked and not changed:
 .
$(printf '%b' "$LISTED" | sed 's/^/ /')
 .
 Each can be updated or turned off from the Extensions view of the editor.
EOF

dpkg-deb --root-owner-group --build "$STAGE/pkg" "$OUT/zernel-editor-addons_${ADDONS_VERSION}_amd64.deb" > /dev/null
echo "    zernel-editor-addons_${ADDONS_VERSION}_amd64.deb"
