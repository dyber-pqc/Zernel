#!/usr/bin/env bash
# Zernel ISO Builder
# Copyright (C) 2026 Dyber, Inc.
#
# Builds a bootable Zernel Linux ISO using Debian live-build.
# Base: Debian 13 "trixie" (KDE Plasma 6, OpenSSL 3.5), with the Linux
# kernel from trixie-backports (7.3 or later), which has sched_ext.
#
# Requires: live-build, debootstrap, squashfs-tools, cargo, dpkg-dev,
#   debhelper, sudo. The desktop profile also needs librsvg2-bin.
#
# Every image is branded as Zernel: its own os-release (zernel-release),
# boot menu (distro/iso/bootloaders) and live user. Check the notes at each
# step before adding anything that would show the base distribution's name.
#
# Usage: sudo ./build-iso.sh [--profile desktop|server] [--arch amd64|arm64]
#
# Profiles:
#   server   no GUI
#   desktop  KDE Plasma 6 with the Zernel Lattice Glass look
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BUILD_DIR="${ZERNEL_BUILD_DIR:-/tmp/zernel-iso-build}"
PROFILE="${ZERNEL_PROFILE:-server}"
ARCH="amd64"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --profile) PROFILE="$2"; shift 2 ;;
        --arch) ARCH="$2"; shift 2 ;;
        *) shift ;;
    esac
done

case "$PROFILE" in
    desktop|server) ;;
    *)
        echo "ERROR: unknown profile '${PROFILE}'. Use: desktop, server."
        exit 1
        ;;
esac

VERSION="0.1.0"
DEBIAN_RELEASE="trixie"
ISO_NAME="zernel-${VERSION}-${PROFILE}-${ARCH}.iso"

# The build, named once: the image says it in /etc/os-release (BUILD_ID),
# and every Zernel package made here carries it in its version
# (distro/scripts/build-deb.sh), so that the packages of a newer build are
# updates of an older one's.
ZERNEL_BUILD_ID="${ZERNEL_BUILD_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
export ZERNEL_BUILD_ID

# Zernel's apt repository (distro/zernel-archive). ZERNEL_APT_SECRETS names
# a folder with its signing keys and password, kept outside the repository.
# With it, the image can fetch updates and the build also makes a signed
# repository of its packages beside the ISO. Without it, the image has the
# repository but no password for it, and no repository is made.
APT_SECRETS="${ZERNEL_APT_SECRETS:-}"
if [ -n "$APT_SECRETS" ] && [ ! -r "$APT_SECRETS/apt-password" ]; then
    echo "ERROR: ZERNEL_APT_SECRETS is set, but ${APT_SECRETS}/apt-password cannot be read."
    exit 1
fi
APT_REPO_NAME="zernel-${VERSION}-apt-repo-${ZERNEL_BUILD_ID}"

echo "╔═══════════════════════════════════════╗"
echo "║     Zernel ISO Builder v${VERSION}          ║"
echo "╚═══════════════════════════════════════╝"
echo ""
echo "  Profile:      ${PROFILE}"
echo "  Architecture: ${ARCH}"
echo "  Debian base:  ${DEBIAN_RELEASE}"
echo "  Repository:   ${REPO_ROOT}"
echo "  Build dir:    ${BUILD_DIR}"
echo "  Output:       ${SCRIPT_DIR}/${ISO_NAME}"
echo "  Build:        ${ZERNEL_BUILD_ID}"
echo "  Apt archive:  $([ -n "$APT_SECRETS" ] && echo "signed, beside the ISO" || echo "none (no ZERNEL_APT_SECRETS)")"
echo ""

# Check prerequisites
REQUIRED_CMDS="lb debootstrap mksquashfs cargo dpkg-buildpackage dh"
if [ "$PROFILE" = "desktop" ]; then
    REQUIRED_CMDS="$REQUIRED_CMDS rsvg-convert"
fi
for cmd in $REQUIRED_CMDS; do
    if ! command -v "$cmd" &> /dev/null; then
        echo "ERROR: ${cmd} not found."
        echo "Install: apt install live-build debootstrap squashfs-tools dpkg-dev debhelper librsvg2-bin"
        exit 1
    fi
done

if [ "$(id -u)" -ne 0 ]; then
    echo "ERROR: Must run as root (sudo)."
    exit 1
fi

# Clean the previous build, but keep live-build's download cache so a
# rebuild does not fetch every package again.
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"
if [ -d .build ]; then
    lb clean > /dev/null 2>&1 || true
fi
find "$BUILD_DIR" -mindepth 1 -maxdepth 1 ! -name cache -exec rm -rf {} +

# ============================================================
# Step 1: Configure live-build
# ============================================================
DEBIAN_MIRROR="http://deb.debian.org/debian"

echo "[1/8] Configuring live-build..."
# Package signatures are verified (apt's default). Do not add
# --apt-secure false or AllowInsecureRepositories here.
#
# loglevel=3 keeps harmless early-boot errors off the screen between the
# boot menu and the login splash (for example systemd-ssh-generator on
# machines without a vsock device). The fail-safe entry stays verbose.
#
# Firmware: live-build's own selection stays off (--firmware-chroot and
# --firmware-binary false). It installs every package in the archive that
# has a file under /lib/firmware, including packages that download firmware
# Zernel may not redistribute and packages whose licence each user has to
# accept. The image gets distro/packages/firmware.list instead (step 2), and
# 05-redistribution.hook.chroot checks the result (step 5).
lb config \
    --architecture "${ARCH}" \
    --distribution "${DEBIAN_RELEASE}" \
    --archive-areas "main contrib non-free non-free-firmware" \
    --firmware-chroot false \
    --firmware-binary false \
    --mirror-bootstrap "${DEBIAN_MIRROR}" \
    --mirror-chroot "${DEBIAN_MIRROR}" \
    --mirror-binary "${DEBIAN_MIRROR}" \
    --parent-mirror-bootstrap "${DEBIAN_MIRROR}" \
    --parent-mirror-chroot "${DEBIAN_MIRROR}" \
    --parent-mirror-binary "${DEBIAN_MIRROR}" \
    --debootstrap-options "--keyring=/usr/share/keyrings/debian-archive-keyring.gpg --include=gpgv,ca-certificates" \
    --binary-images iso-hybrid \
    --bootappend-live "boot=live components quiet loglevel=3" \
    --iso-application "Zernel" \
    --iso-publisher "Dyber, Inc." \
    --iso-preparer "Dyber, Inc." \
    --iso-volume "Zernel ${VERSION}" \
    --memtest none

# The kernel: the base distribution's signed kernel from trixie-backports,
# which has sched_ext (the release's 6.12 kernel does not). The source and
# the pin are in the image as well as in the build, so that updates follow
# the same kernel (distro/kernel). Files in config/archives without a
# .chroot or .binary suffix are used for both.
mkdir -p config/archives
install -m 0644 "$REPO_ROOT/distro/kernel/zernel-kernel.list" config/archives/zernel-kernel.list
install -m 0644 "$REPO_ROOT/distro/kernel/zernel-kernel.pref" config/archives/zernel-kernel.pref

# Boot menu: Zernel artwork and entry names instead of live-build's own
mkdir -p config/bootloaders
cp -r "$REPO_ROOT/distro/iso/bootloaders/." config/bootloaders/

# Live session: Zernel host and user names instead of live-config's defaults
mkdir -p config/includes.chroot/etc/live/config.conf.d
cat > config/includes.chroot/etc/live/config.conf.d/zernel.conf << 'LIVECONF'
LIVE_HOSTNAME="zernel"
LIVE_USERNAME="zernel"
LIVE_USER_FULLNAME="Zernel Live User"
LIVECONF

# Live session only: do not lock the screen after a few idle minutes. The
# live user has a well-known password that people trying the image will
# not think to type. This file is part of the live image, not of any
# package, so an installed system locks as usual.
if [ "$PROFILE" = "desktop" ]; then
    mkdir -p config/includes.chroot/etc/xdg
    cat > config/includes.chroot/etc/xdg/kscreenlockerrc << 'LOCKCONF'
[Daemon]
Autolock=false
LockOnResume=false
LOCKCONF
fi

# ============================================================
# Step 2: Add package lists
# ============================================================
echo "[2/8] Adding package lists..."
cp "$REPO_ROOT/distro/packages/base-packages.list" \
    config/package-lists/base.list.chroot
cp "$REPO_ROOT/distro/packages/ai-ml-stack.list" \
    config/package-lists/ai-ml.list.chroot
# The only firmware on the image. See the notes in the list before adding
# to it.
cp "$REPO_ROOT/distro/packages/firmware.list" \
    config/package-lists/firmware.list.chroot

if [ "$PROFILE" = "desktop" ]; then
    echo "  Adding KDE Plasma desktop packages..."
    cp "$REPO_ROOT/distro/packages/plasma-packages.list" \
        config/package-lists/plasma.list.chroot
    cp "$REPO_ROOT/distro/packages/desktop-apps.list" \
        config/package-lists/desktop-apps.list.chroot
fi

# ============================================================
# Step 3: NVIDIA repository
# ============================================================
echo "[3/8] Adding NVIDIA repository..."
# Fix /dev/null inside chroot (WSL workaround)
mkdir -p config/hooks/live
cat > config/hooks/live/00-fix-dev-null.hook.chroot << 'DEVFIX'
#!/bin/bash
# WSL workaround: ensure /dev/null exists and is writable
if [ ! -c /dev/null ]; then
    mknod -m 666 /dev/null c 1 3 2>/dev/null || true
fi
chmod 666 /dev/null 2>/dev/null || true
DEVFIX
chmod +x config/hooks/live/00-fix-dev-null.hook.chroot

# The NVIDIA repository is only configured, with its own signing key.
# Nothing from it is bundled: CUDA is installed from the vendor on demand.
if [ "$ARCH" = "amd64" ]; then
    cat > config/hooks/live/01-nvidia-keyring.hook.chroot << 'HOOK'
#!/bin/bash
set -e
apt-get update -qq
apt-get install -y --no-install-recommends gnupg curl ca-certificates
curl -fsSL https://developer.download.nvidia.com/compute/cuda/repos/debian13/x86_64/8793F200.pub | gpg --dearmor -o /usr/share/keyrings/nvidia-cuda.gpg
echo "deb [signed-by=/usr/share/keyrings/nvidia-cuda.gpg] https://developer.download.nvidia.com/compute/cuda/repos/debian13/x86_64/ /" > /etc/apt/sources.list.d/nvidia-cuda.list
apt-get update -qq
echo "NVIDIA repository configured"
HOOK
    chmod +x config/hooks/live/01-nvidia-keyring.hook.chroot
fi

# ============================================================
# Step 4: Build Zernel binaries
# ============================================================
echo "[4/8] Building Zernel binaries..."
(cd "$REPO_ROOT" && cargo build --workspace --release)
# scx_layered, the sched_ext scheduler Zernel's CPU policy runs on: the
# sched-ext project's release, checked against the checksum in the script
# and built unchanged. Its source, with the crates it was built with, is
# put beside the ISO (GPL-2.0).
SCX_OUT="$BUILD_DIR/scx"
bash "$REPO_ROOT/distro/scripts/build-scx.sh" "$SCX_OUT" "$BUILD_DIR/cache/scx"

# The programs go into packages (distro/programs), so that apt can update
# them: copied to a scratch place with the programs and their service,
# D-Bus, polkit and launcher files staged beside the packaging.
PROGRAMS="$BUILD_DIR/programs-src"
PROGRAM_DEBS="$BUILD_DIR/programs-debs"
mkdir -p "$PROGRAMS" "$PROGRAM_DEBS"
cp -r "$REPO_ROOT/distro/programs/." "$PROGRAMS/"
mkdir -p "$PROGRAMS/bin" "$PROGRAMS/system"
for program in zernel zernel-scheduler zernel-dashboard zernel-pqcd zernel-readiness-center; do
    install -m 0755 "$REPO_ROOT/target/release/$program" "$PROGRAMS/bin/"
done
install -m 0755 "$REPO_ROOT/target/release/zernel-ebpf" "$PROGRAMS/bin/zerneld"
install -m 0755 "$SCX_OUT/scx_layered" "$PROGRAMS/bin/"
mkdir -p "$PROGRAMS/scx"
install -m 0644 "$SCX_OUT/crate-licences.txt" "$PROGRAMS/scx/"
mkdir -p "$PROGRAMS/scheduler"
install -m 0644 "$REPO_ROOT/zernel-scheduler/layers.json" "$PROGRAMS/scheduler/"
# install, not cp: these are 0644 whatever their mode in the checkout.
install -m 0644 "$REPO_ROOT/distro/systemd/zerneld.service" \
    "$REPO_ROOT/distro/systemd/zernel-scheduler.service" \
    "$REPO_ROOT/distro/systemd/zernel-dashboard.service" \
    "$REPO_ROOT/zernel-pqcd/system/zernel-pqcd.service" \
    "$REPO_ROOT/zernel-pqcd/system/org.dyber.zernel.Pqcd.service" \
    "$REPO_ROOT/zernel-pqcd/system/org.dyber.zernel.Pqcd.conf" \
    "$REPO_ROOT/zernel-pqcd/system/org.dyber.zernel.pqcd.policy" \
    "$REPO_ROOT/zernel-desktop/apps/readiness-center/org.dyber.zernel.readiness-center.desktop" \
    "$PROGRAMS/system/"
install -m 0644 "$REPO_ROOT/LICENSE-ENTERPRISE" "$PROGRAMS/"
bash "$REPO_ROOT/distro/scripts/build-deb.sh" "$PROGRAMS" "$PROGRAM_DEBS"

# ML tools are not on the image. `zernel install <tool>` puts them into an
# environment of the user who asks (zernel-cli/src/commands/install.rs).

# ============================================================
# Step 5: Build Zernel packages
# ============================================================
echo "[5/8] Building Zernel packages..."
# Every .deb in config/packages.chroot is installed into the image.
mkdir -p config/packages.chroot

# All profiles: the Zernel identity (os-release, banners, dpkg vendor) and
# the Selawik font, which the boot menu artwork is drawn with.
bash "$REPO_ROOT/distro/scripts/build-deb.sh" "$REPO_ROOT/distro/zernel-release" config/packages.chroot
bash "$REPO_ROOT/distro/scripts/build-deb.sh" "$REPO_ROOT/zernel-desktop/fonts/fonts-selawik" config/packages.chroot
# The programs of step 4, all but the Readiness Center, which needs a desktop.
for deb in "$PROGRAM_DEBS"/*.deb; do
    case "$(basename "$deb")" in
        zernel-readiness-center_*) ;;
        *) cp "$deb" config/packages.chroot/ ;;
    esac
done
# Zernel's apt repository. Its password is not in the package (a .deb stays
# in apt's download cache, which every user can read): when this build has
# it, the image gets the login file directly, readable by root only.
bash "$REPO_ROOT/distro/scripts/build-deb.sh" "$REPO_ROOT/distro/zernel-archive" config/packages.chroot
if [ -n "$APT_SECRETS" ]; then
    bash "$REPO_ROOT/distro/scripts/write-apt-login.sh" "$APT_SECRETS/apt-password" config/includes.chroot
fi
cp "$REPO_ROOT/distro/iso/hooks/04-zernel-branding.hook.chroot" config/hooks/live/
chmod +x config/hooks/live/04-zernel-branding.hook.chroot

if [ "$PROFILE" = "desktop" ]; then
    bash "$REPO_ROOT/zernel-desktop/build-debs.sh" config/packages.chroot
    cp "$REPO_ROOT/distro/iso/hooks/03-plasma-setup.hook.chroot" config/hooks/live/
    chmod +x config/hooks/live/03-plasma-setup.hook.chroot

    # The Readiness Center, the console of the readiness daemon, with its
    # entry in the launcher (step 4). Its icon comes with the Zernel icon
    # theme.
    cp "$PROGRAM_DEBS"/zernel-readiness-center_*.deb config/packages.chroot/

    # Zernel ML Studio: the VSCodium editor, the two Zernel extensions for
    # it, and Python and notebook support. The editor and the add-ons are
    # other people's work, fetched as they publish it and checked against
    # the versions and checksums named in fetch-editor.sh. The downloads
    # are kept in the cache directory, which outlives a build.
    bash "$REPO_ROOT/distro/scripts/build-deb.sh" "$REPO_ROOT/zernel-desktop/apps/ml-studio" config/packages.chroot \
        --exclude=./extension/node_modules --exclude=./extension/test --exclude=./extension/fixtures
    bash "$REPO_ROOT/distro/scripts/fetch-editor.sh" config/packages.chroot "$BUILD_DIR/cache/zernel-editor"

    # The live session signs in without a password, so there is nothing to
    # open a wallet with. Left on, the wallet service answers the first
    # program that asks for it with a set-up wizard, and holds that program
    # up while it waits: ML Studio took minutes to appear. This file is
    # part of the live image only. An installed system has no such file,
    # and opens its wallet with the password given at sign-in.
    mkdir -p config/includes.chroot/etc/xdg
    printf '[Wallet]\nEnabled=false\n' > config/includes.chroot/etc/xdg/kwalletrc
fi

# Disk installer (distro/installer): the script, the package lists it reads
# and the Zernel packages built above, which it installs on the target so
# an installed system matches this image. It is zernel-disk-install because
# `zernel install` is the command that adds ML tools.
INSTALLER_DIR=config/includes.chroot/opt/zernel/installer
mkdir -p "$INSTALLER_DIR/packages" "$INSTALLER_DIR/debs"
mkdir -p config/includes.chroot/usr/local/bin
cp "$REPO_ROOT/distro/installer/zernel-disk-install.sh" config/includes.chroot/usr/local/bin/zernel-disk-install
chmod +x config/includes.chroot/usr/local/bin/zernel-disk-install
cp "$REPO_ROOT"/distro/packages/*.list "$INSTALLER_DIR/packages/"
cp config/packages.chroot/*.deb "$INSTALLER_DIR/debs/"
cp "$REPO_ROOT/distro/installer/live-packages.list" config/package-lists/installer.list.chroot

# All profiles: fail the build if the image holds anything Zernel may not
# redistribute. The hook runs after every package is installed and reads
# firmware.list from the installer's copy of the package lists.
cp "$REPO_ROOT/distro/iso/hooks/05-redistribution.hook.chroot" config/hooks/live/
chmod +x config/hooks/live/05-redistribution.hook.chroot

# ============================================================
# Step 6: Add sysctl configuration
# ============================================================
echo "[6/8] Adding sysctl configuration..."
mkdir -p config/includes.chroot/etc/sysctl.d
# install, not cp: configuration files are 0644 in the image whatever their
# mode in the checkout. A checkout that came through Windows marks every
# file executable, and systemd complains about such unit files at each boot.
install -m 0644 "$REPO_ROOT/distro/sysctl/99-zernel.conf" config/includes.chroot/etc/sysctl.d/

mkdir -p config/includes.chroot/etc/zernel

# ============================================================
# Step 7: Add systemd services
# ============================================================
echo "[7/8] Adding systemd services..."
mkdir -p config/includes.chroot/lib/systemd/system
# The services of zernel's own programs come with their packages (step 4):
# zerneld and the scheduler start at boot, zernel-pqcd is started over
# D-Bus when asked, the dashboard only when enabled. Ollama's is not a
# Zernel program's.
install -m 0644 "$REPO_ROOT/distro/systemd/ollama.service" config/includes.chroot/lib/systemd/system/

# The build, for the branding hook to write into /etc/os-release.
mkdir -p config/includes.chroot/etc/zernel
printf '%s\n' "$ZERNEL_BUILD_ID" > config/includes.chroot/etc/zernel/build-id

# Enable services on boot
cat > config/hooks/live/02-zernel-services.hook.chroot << 'HOOK'
#!/bin/bash
systemctl enable zerneld.service || true

# The kernel has sched_ext, which Zernel's scheduling policy needs, and is
# the one from trixie-backports. zernel-scheduler.service is not enabled:
# `zernel sched on` switches it on (docs/scheduler.md).
KERNEL_CONFIGS=(/boot/config-*)
[ -e "${KERNEL_CONFIGS[0]}" ] || {
    echo "ERROR: the image has no kernel" >&2
    exit 1
}
for config in "${KERNEL_CONFIGS[@]}"; do
    grep -q '^CONFIG_SCHED_CLASS_EXT=y$' "$config" || {
        echo "ERROR: the kernel of $config has no sched_ext" >&2
        exit 1
    }
done
dpkg-query -W -f '${Version}\n' linux-image-amd64 | grep -q '~bpo' || {
    echo "ERROR: linux-image-amd64 is not the one from trixie-backports" >&2
    exit 1
}
[ -x /usr/libexec/zernel/scx_layered ] || {
    echo "ERROR: /usr/libexec/zernel/scx_layered is not in the image" >&2
    exit 1
}
/usr/bin/zernel-scheduler --check-config > /dev/null || {
    echo "ERROR: zernel-scheduler does not accept its layer configuration" >&2
    exit 1
}

# Zernel's programs come as packages, into /usr/bin, and nothing of them
# is left in /usr/local/bin, where an older image had them.
for program in zernel zerneld zernel-scheduler zernel-pqcd; do
    [ -x "/usr/bin/$program" ] || {
        echo "ERROR: /usr/bin/$program is not in the image" >&2
        exit 1
    }
    [ ! -e "/usr/local/bin/$program" ] || {
        echo "ERROR: /usr/local/bin/$program is in the image" >&2
        exit 1
    }
done
# The readiness daemon is started on demand, not enabled. It must at least
# start against the image's libraries.
/usr/bin/zernel-pqcd --version > /dev/null || {
    echo "ERROR: zernel-pqcd does not run in the image" >&2
    exit 1
}
# The same for its console, on the images that have one.
if [ -e /usr/bin/zernel-readiness-center ]; then
    /usr/bin/zernel-readiness-center --version > /dev/null || {
        echo "ERROR: zernel-readiness-center does not run in the image" >&2
        exit 1
    }
fi
# Zernel's apt repository is set up, with the keys apt and the ML-DSA check
# need, and every Zernel package carries the build in its version.
for file in /etc/apt/sources.list.d/zernel.sources /usr/share/keyrings/zernel-archive-keyring.pgp \
    /usr/share/zernel-archive/zernel-apt-mldsa.pub.pem /usr/lib/zernel-archive/check-mldsa; do
    [ -e "$file" ] || {
        echo "ERROR: $file is not in the image" >&2
        exit 1
    }
done
BUILD_ID="$(cat /etc/zernel/build-id)"
dpkg-query -W -f '${Version}\n' zernel-cli | grep -q "+${BUILD_ID}\$" || {
    echo "ERROR: zernel-cli does not carry the build ${BUILD_ID} in its version" >&2
    exit 1
}
[ -e /etc/apt/auth.conf.d/zernel.conf ] || echo "WARNING: the image has no password for Zernel's repository, so it cannot fetch updates" >&2
# The password is only in that file, readable by root only, and in no
# package: a .deb stays in apt's download cache, which every user can read.
if [ -e /etc/apt/auth.conf.d/zernel.conf ]; then
    [ "$(stat -c '%a %U' /etc/apt/auth.conf.d/zernel.conf)" = "600 root" ] || {
        echo "ERROR: the login file of Zernel's repository can be read by other users" >&2
        exit 1
    }
fi
[ ! -e /usr/share/zernel-archive/zernel.conf ] || {
    echo "ERROR: the zernel-archive package carries the repository's password" >&2
    exit 1
}
# Hardening: the firewall and the security updates start by themselves, and
# zerneld answers this machine only.
for unit in zernel-firewall.service apt-daily.timer apt-daily-upgrade.timer; do
    systemctl is-enabled --quiet "$unit" || {
        echo "ERROR: $unit is not enabled" >&2
        exit 1
    }
done
/usr/lib/zernel-firewall/zernel-firewall show | grep -q 'policy drop' || {
    echo "ERROR: the Zernel firewall does not drop what it does not allow" >&2
    exit 1
}
[ "$(apt-config dump APT::Periodic::Unattended-Upgrade)" = 'APT::Periodic::Unattended-Upgrade "1";' ] || {
    echo "ERROR: security updates are not installed by themselves" >&2
    exit 1
}
grep -q '^Environment=ZERNEL_LISTEN=127.0.0.1$' /usr/lib/systemd/system/zerneld.service || {
    echo "ERROR: zerneld does not listen on this machine only" >&2
    exit 1
}
# Zernel ML Studio, on the images that have the editor: every part is where
# the editor looks for it, its launcher has taken the place of VSCodium's,
# and the scripts of the Zernel extension are at least well-formed.
if [ -d /usr/share/codium ]; then
    EXTENSIONS=/usr/share/codium/resources/app/extensions
    for part in zernel-ml-studio zernel-editor-look ms-python.python ms-python.debugpy \
        ms-toolsai.jupyter ms-toolsai.jupyter-renderers; do
        [ -f "$EXTENSIONS/$part/package.json" ] || {
            echo "ERROR: the editor extension $part is not in the image" >&2
            exit 1
        }
    done
    grep -q '^Name=Zernel ML Studio$' /usr/share/applications/com.visualstudio.CodeOSS.desktop || {
        echo "ERROR: the launcher of the editor is not the Zernel ML Studio one" >&2
        exit 1
    }
    if command -v node > /dev/null; then
        while read -r script; do
            node --check "$script" || {
                echo "ERROR: $script does not parse" >&2
                exit 1
            }
        done < <(find "$EXTENSIONS/zernel-ml-studio" -name '*.js')
    fi
    python3 -c 'import ipykernel' || {
        echo "ERROR: notebooks have no Python kernel in the image (python3-ipykernel)" >&2
        exit 1
    }
    # The editor keeps its own font cache, in another format than the
    # system's. zernel-ml-studio builds it when it is installed. Every font
    # is in place by now, so build it once more, and say what is there:
    # without it the first start of the editor on the live image takes
    # more than a minute and a half.
    /usr/lib/zernel-ml-studio/warm-font-cache || true
    FORMATS="$(find /var/cache/fontconfig -name '*.cache-*' | sed 's/.*\.cache-/cache-/' | sort | uniq -c | tr -s ' ' | tr '\n' ';')"
    echo "Zernel: font caches in the image:${FORMATS}"
    if [ "$(find /var/cache/fontconfig -name '*.cache-*' | sed 's/.*\.cache-//' | sort -u | wc -l)" -lt 2 ]; then
        echo "WARNING: the editor's font cache was not built. Its first start will be slow." >&2
    fi
fi
HOOK
chmod +x config/hooks/live/02-zernel-services.hook.chroot

# ============================================================
# Step 8: Build the ISO
# ============================================================
echo "[8/8] Building ISO (this may take 15-30 minutes)..."

# WSL workaround: ensure /dev/null exists in chroot before lb build
if [ -d "chroot" ]; then
    [ -c chroot/dev/null ] || mknod -m 666 chroot/dev/null c 1 3 2>/dev/null || true
fi

lb build

if [ -f "live-image-${ARCH}.hybrid.iso" ]; then
    mv "live-image-${ARCH}.hybrid.iso" "$SCRIPT_DIR/$ISO_NAME"
    echo ""
    echo "ISO built successfully: $SCRIPT_DIR/$ISO_NAME"
    echo "Size: $(du -h "$SCRIPT_DIR/$ISO_NAME" | cut -f1)"
    echo ""
    echo "Write to USB: sudo dd if=$ISO_NAME of=/dev/sdX bs=4M status=progress"
    # The source of the GPL-2.0 program built in step 4, beside the image
    # that carries it.
    install -m 0644 "$SCX_OUT"/scx-*-source.tar.xz "$SCRIPT_DIR/"
else
    echo "ERROR: ISO build failed. Check logs above."
    exit 1
fi

# Zernel's apt repository of this build's packages, signed, beside the ISO:
# uploaded as it is to publish the build as an update
# (T:\zernel-os-dyber\apt-site\README.md outside the repository).
if [ -n "$APT_SECRETS" ]; then
    echo "Building the apt repository of this build..."
    bash "$REPO_ROOT/distro/scripts/build-apt-repo.sh" config/packages.chroot \
        "$SCRIPT_DIR/$APT_REPO_NAME" "$APT_SECRETS" "$REPO_ROOT/target/release/zernel"
fi
