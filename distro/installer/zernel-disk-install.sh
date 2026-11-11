#!/usr/bin/env bash
# Zernel Disk Installer
# Copyright (C) 2026 Dyber, Inc.
#
# Installs Zernel from the live image onto a disk. The installed system
# matches the live image: the same base release and package lists, the
# Zernel identity (zernel-release, fonts-selawik) and, for the desktop
# profile, KDE Plasma 6 with the Zernel Lattice Glass look.
#
# distro/iso/build-iso.sh ships this script on every ISO as
# /usr/local/bin/zernel-disk-install, together with what it reads:
#   /opt/zernel/installer/packages/   the package lists from distro/packages
#   /opt/zernel/installer/debs/       the Zernel packages built for the ISO
#
# This is not "zernel install". That command adds ML tools for a user
# (zernel-cli/src/commands/install.rs).
#
# Usage: sudo zernel-disk-install
#
# Every question is asked first, then the installation runs unattended.
# Answers are read from standard input, one per line, so a run can be
# scripted: profile (desktop image only), disk, hostname, user name,
# password, password again, and "yes" to confirm.
#
# Keep the base distribution's name out of everything this script prints
# and writes where users see it. Package names and mirror URLs are the only
# exceptions.
set -euo pipefail

VERSION="0.1.0"

# Base system. Package signatures are verified (debootstrap --force-check-sig
# and apt's default). Never add --no-check-gpg, AllowInsecureRepositories or
# trusted=yes here.
SUITE="trixie"
MIRROR="http://deb.debian.org/debian"
SECURITY_MIRROR="http://security.debian.org/debian-security"
COMPONENTS="main contrib non-free non-free-firmware"
ARCHIVE_KEYRING="/usr/share/keyrings/debian-archive-keyring.gpg"

INSTALLER_DIR="${ZERNEL_INSTALLER_DIR:-/opt/zernel/installer}"
LIST_DIR="$INSTALLER_DIR/packages"
DEB_DIR="$INSTALLER_DIR/debs"
MOUNT="/mnt/zernel-target"
TARGET_DEB_DIR="/var/cache/zernel-installer"

# Zernel packages, built by distro/scripts/build-deb.sh and
# zernel-desktop/build-debs.sh. Every profile gets the first group. The
# desktop profile gets every package the desktop image carries, which must
# include the second group.
ZERNEL_PACKAGES="zernel-release fonts-selawik"
ZERNEL_DESKTOP_PACKAGES="zernel-desktop-theme zernel-plasma-widgets zernel-desktop-settings"

# Package lists, as used by distro/iso/build-iso.sh.
BASE_LISTS="base-packages ai-ml-stack"
DESKTOP_LISTS="plasma-packages desktop-apps"

# What an installed system needs and a live image does not: a boot loader
# for both firmware types, sudo for the first user, and locales.
INSTALLED_SYSTEM_PACKAGES="grub-efi-amd64 grub-pc-bin sudo locales"
# Never installed. The signed boot loader only reads its configuration from
# a directory named after the base distribution, so it cannot start a system
# installed under the Zernel name. Secure Boot is therefore not supported.
EXCLUDED_PACKAGES="grub-efi-amd64-signed shim-signed"
# The desktop profile gets its network from Plasma (NetworkManager).
SERVER_NETWORK_PACKAGES="ifupdown dhcpcd-base"

# Smallest disk the installer accepts, in GiB. A fresh server install uses
# about 4 GiB and a desktop install about 8 GiB, plus the package downloads
# while installing (about 1 and 2 GiB).
MIN_DISK_GIB_SERVER=10
MIN_DISK_GIB_DESKTOP=20

TOTAL_STEPS=9
STEP=0

step() {
    STEP=$((STEP + 1))
    echo ""
    echo "[${STEP}/${TOTAL_STEPS}] $*"
}

die() {
    echo "ERROR: $*" >&2
    exit 1
}

# ask <variable> <prompt> [silent]
# Reads one line. The prompt is printed even when answers are piped in.
ask() {
    local reply
    printf '%s' "$2"
    if [ "${3:-}" = "silent" ] && [ -t 0 ]; then
        IFS= read -r -s reply || { echo ""; die "No answer given."; }
        echo ""
    else
        IFS= read -r reply || { echo ""; die "No answer given."; }
        [ -t 0 ] || echo ""
    fi
    printf -v "$1" '%s' "$reply"
}

# A wrong answer is asked again at a terminal. A scripted run stops instead,
# so that the remaining answers are never read as answers to other questions.
invalid() {
    echo "  $*"
    [ -t 0 ] || die "Invalid answer in scripted input."
}

# Run a command inside the target system.
in_target() {
    chroot "$MOUNT" /usr/bin/env \
        DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8 LANG=C.UTF-8 \
        PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
        "$@" < /dev/null
}

# The same, for commands that read standard input.
in_target_stdin() {
    chroot "$MOUNT" /usr/bin/env \
        DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8 LANG=C.UTF-8 \
        PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
        "$@"
}

# Package names in a list file, without comments and blank lines.
read_list() {
    sed -e 's/#.*//' -e 's/[[:space:]]//g' -e '/^$/d' "$1"
}

# The one .deb in DEB_DIR for a package name.
find_deb() {
    local matches=("$DEB_DIR/$1"_*.deb)
    [ -e "${matches[0]}" ] || return 1
    [ "${#matches[@]}" -eq 1 ] || return 1
    printf '%s\n' "${matches[0]}"
}

# The disk the live image was started from, so it is never offered.
live_medium_disk() {
    local source parent
    source="$(findmnt -n -o SOURCE /run/live/medium 2>/dev/null || true)"
    [ -n "$source" ] || return 0
    parent="$(lsblk -n -o PKNAME "$source" 2>/dev/null | head -n 1 || true)"
    if [ -n "$parent" ]; then
        echo "$parent"
    else
        echo "${source#/dev/}"
    fi
}

list_disks() {
    local skip
    skip="$(live_medium_disk)"
    lsblk -d -n -o NAME,SIZE,TYPE,MODEL |
        awk -v skip="$skip" '$3 == "disk" && $1 != skip && $1 !~ /^(zram|ram|loop|fd)/ {
            model = ""
            for (i = 4; i <= NF; i++) model = model " " $i
            printf "  %-12s %8s %s\n", $1, $2, model
        }'
}

# Wired network interfaces, for the server profile.
wired_interfaces() {
    local path
    for path in /sys/class/net/*; do
        [ -e "$path/device" ] || continue
        [ ! -d "$path/wireless" ] || continue
        [ "$(cat "$path/type" 2>/dev/null)" = "1" ] || continue
        echo "${path##*/}"
    done
}

# Every package on the live image that carries device firmware or CPU
# microcode. The live image has what distro/packages/firmware.list names, so
# hardware that works in the live session keeps working after installation.
live_firmware_packages() {
    { dpkg -S /usr/lib/firmware /lib/firmware 2>/dev/null || true; } |
        sed -e 's|:[[:space:]]*/.*$||' |
        tr ',' '\n' |
        sed -e 's/[[:space:]]//g' -e 's/:.*$//' |
        { grep -E '^[a-z0-9][a-z0-9+.-]+$' || true; } |
        sort -u
}

# Stop what the installer was running when it is interrupted: its own
# children (the base system download, apt) and anything inside the target.
stop_target_processes() {
    local pid root
    pkill -TERM -P $$ 2> /dev/null || true
    for pid in /proc/[0-9]*; do
        root="$(readlink "$pid/root" 2>/dev/null || true)"
        case "$root" in
            "$MOUNT" | "$MOUNT"/*) kill "${pid#/proc/}" 2>/dev/null || true ;;
        esac
    done
}

# Remove what only the installation needed and unmount the target.
release_target() {
    [ "$TARGET_MOUNTED" -eq 1 ] || return 0
    stop_target_processes
    mountpoint -q "$MOUNT" 2> /dev/null || return 0
    rm -f "$MOUNT/usr/sbin/policy-rc.d"
    rm -rf "${MOUNT:?}${TARGET_DEB_DIR}"
    sync
    if ! umount -R "$MOUNT" 2> /dev/null; then
        sleep 2
        stop_target_processes
        umount -R "$MOUNT"
    fi
}

TARGET_MOUNTED=0
INSTALL_STARTED=0
INSTALL_DONE=0

cleanup() {
    local status=$?
    trap - EXIT
    # Finish cleaning up even if another signal arrives.
    trap '' INT TERM HUP
    release_target || echo "WARNING: could not unmount ${MOUNT}." >&2
    if [ "$INSTALL_STARTED" -eq 1 ] && [ "$INSTALL_DONE" -ne 1 ]; then
        # An interrupted run must not report success.
        [ "$status" -ne 0 ] || status=1
        echo "" >&2
        echo "ERROR: The installation did not finish. ${TARGET} does not hold a" >&2
        echo "working system. Fix the problem reported above and run the installer again." >&2
    fi
    exit "$status"
}

usage() {
    echo "Usage: sudo zernel-disk-install"
    echo ""
    echo "Installs Zernel from the live image onto a disk. The installer asks for"
    echo "the disk, a hostname and the first user, then erases that disk."
    echo "Answers can also be piped in, one per line."
}

case "${1:-}" in
    "") ;;
    -h | --help)
        usage
        exit 0
        ;;
    *)
        echo "ERROR: unknown option '$1'." >&2
        usage >&2
        exit 1
        ;;
esac

if [ "$(id -u)" -ne 0 ]; then
    echo "ERROR: The installer must be run as root." >&2
    echo "Usage: sudo zernel-disk-install" >&2
    exit 1
fi

# Work in a private mount namespace. The target's mounts are then invisible
# to the rest of the live session, so no service there can hold on to them
# and keep the disk busy, and the kernel removes them once the installer and
# everything it started have exited, however that happens. To look inside a
# running installation from another terminal:
#   sudo nsenter -t <installer pid> -m
if [ -z "${ZERNEL_INSTALL_NAMESPACE:-}" ]; then
    command -v unshare > /dev/null || die "unshare not found. Install it with: sudo apt-get install util-linux"
    exec env ZERNEL_INSTALL_NAMESPACE=1 unshare --mount --propagation private -- "$BASH" "$0" "$@"
fi

trap cleanup EXIT

echo "╔═══════════════════════════════════════╗"
echo "║     Zernel Installer v${VERSION}           ║"
echo "║     Zernel, powered by Dyber          ║"
echo "╚═══════════════════════════════════════╝"

# ============================================================
# Step 1: Live environment and hardware
# ============================================================
step "Checking the live environment..."

[ "$(dpkg --print-architecture)" = "amd64" ] ||
    die "This installer supports 64-bit x86 (amd64) systems only."

MISSING=""
for tool in debootstrap parted partprobe mkfs.fat mkfs.ext4 wipefs lsblk blkid \
    blockdev findmnt udevadm wget gpgv chroot; do
    command -v "$tool" > /dev/null || MISSING="$MISSING $tool"
done
if [ -n "$MISSING" ]; then
    echo "ERROR: Missing tools:${MISSING}" >&2
    echo "Install them with: sudo apt-get install debootstrap parted dosfstools e2fsprogs gpgv wget" >&2
    exit 1
fi

[ -r "$ARCHIVE_KEYRING" ] ||
    die "${ARCHIVE_KEYRING} is missing, so package signatures cannot be verified."

{ [ -d "$LIST_DIR" ] && [ -d "$DEB_DIR" ]; } ||
    die "Installer files not found in ${INSTALLER_DIR}. Run the installer from the Zernel live image."

for list in $BASE_LISTS; do
    [ -r "$LIST_DIR/$list.list" ] || die "Package list ${LIST_DIR}/${list}.list is missing."
done
for package in $ZERNEL_PACKAGES; do
    find_deb "$package" > /dev/null || die "Expected exactly one ${package} package in ${DEB_DIR}."
done

# The desktop profile needs the desktop packages, which only the desktop
# image carries.
DESKTOP_AVAILABLE=1
for package in $ZERNEL_DESKTOP_PACKAGES; do
    find_deb "$package" > /dev/null || DESKTOP_AVAILABLE=0
done
for list in $DESKTOP_LISTS; do
    [ -r "$LIST_DIR/$list.list" ] || DESKTOP_AVAILABLE=0
done

# What makes the readiness daemon reachable: its name on the system bus,
# and the polkit actions that say who may read its report and apply a fix.
PQCD_BUS_FILES="/usr/share/dbus-1/system-services/org.dyber.zernel.Pqcd.service
/usr/share/dbus-1/system.d/org.dyber.zernel.Pqcd.conf
/usr/share/polkit-1/actions/org.dyber.zernel.pqcd.policy"

for file in /usr/local/bin/zernel /usr/local/bin/zerneld /usr/local/bin/zernel-scheduler \
    /usr/local/bin/zernel-pqcd \
    /etc/sysctl.d/99-zernel.conf /lib/systemd/system/zerneld.service \
    /lib/systemd/system/zernel-scheduler.service /lib/systemd/system/zernel-pqcd.service \
    $PQCD_BUS_FILES; do
    [ -e "$file" ] || die "${file} is missing. Run the installer from the Zernel live image."
done

if mountpoint -q "$MOUNT" 2>/dev/null; then
    die "${MOUNT} is in use, probably by an earlier run. Unmount it with: sudo umount -R ${MOUNT}"
fi

if [ -d /sys/firmware/efi ]; then
    FIRMWARE="UEFI"
else
    FIRMWARE="BIOS"
fi

CPU_MODEL="$(lscpu 2> /dev/null | sed -n 's/^Model name:[[:space:]]*//p' | head -n 1 || true)"
echo "  CPU:        ${CPU_MODEL:-unknown}"
echo "  Cores:      $(nproc)"
echo "  Memory:     $(free -h | awk '/^Mem:/{print $2}')"
if command -v nvidia-smi > /dev/null && GPU_NAMES="$(nvidia-smi --query-gpu=name --format=csv,noheader 2> /dev/null)"; then
    echo "  GPUs:       $(echo "$GPU_NAMES" | wc -l)x $(echo "$GPU_NAMES" | head -n 1)"
else
    echo "  GPUs:       no NVIDIA driver loaded"
fi
echo "  NUMA nodes: $(find /sys/devices/system/node -maxdepth 1 -name 'node[0-9]*' 2> /dev/null | wc -l)"
echo "  Firmware:   ${FIRMWARE}"
echo "  Network:    $(wired_interfaces | tr '\n' ' ')"

# The base system is downloaded, so check for a connection before any disk
# is touched.
wget -q --spider -T 20 -t 2 "${MIRROR}/dists/${SUITE}/InRelease" ||
    die "The package mirror (${MIRROR}) cannot be reached. Connect to a network and run the installer again."
echo "  Mirror:     reachable"

# ============================================================
# Questions
# ============================================================
echo ""
if [ "$DESKTOP_AVAILABLE" -eq 1 ]; then
    echo "Select installation profile:"
    echo "  1) Server    No graphical interface, for GPU compute and remote use"
    echo "  2) Desktop   KDE Plasma 6 desktop with the Zernel Lattice Glass look"
    while true; do
        ask PROFILE_CHOICE "Profile [1/2] (default: 2): "
        case "$PROFILE_CHOICE" in
            1) PROFILE="server"; break ;;
            2 | "") PROFILE="desktop"; break ;;
            *) invalid "Answer 1 or 2." ;;
        esac
    done
else
    PROFILE="server"
    echo "This image installs the server profile. Use the desktop image for the desktop."
fi
echo "  Profile: ${PROFILE}"

if [ "$PROFILE" = "desktop" ]; then
    MIN_DISK_GIB="$MIN_DISK_GIB_DESKTOP"
else
    MIN_DISK_GIB="$MIN_DISK_GIB_SERVER"
fi

echo ""
DISKS="$(list_disks)"
[ -n "$DISKS" ] || die "No disk found to install to."
echo "Available disks:"
echo "$DISKS"
LIVE_DISK="$(live_medium_disk)"
while true; do
    ask TARGET_DISK "Install to disk (for example: sda, nvme0n1): "
    TARGET_DISK="${TARGET_DISK#/dev/}"
    TARGET="/dev/${TARGET_DISK}"
    if [ -z "$TARGET_DISK" ] || [ ! -b "$TARGET" ] ||
        [ "$(lsblk -d -n -o TYPE "$TARGET" 2> /dev/null)" != "disk" ]; then
        invalid "${TARGET} is not a disk."
    elif [ "$TARGET_DISK" = "$LIVE_DISK" ]; then
        invalid "${TARGET} holds the live image."
    elif lsblk -n -o MOUNTPOINTS "$TARGET" | grep -q .; then
        invalid "${TARGET} is in use. Unmount its partitions first."
    elif [ "$(blockdev --getsize64 "$TARGET")" -lt $((MIN_DISK_GIB * 1024 * 1024 * 1024)) ]; then
        invalid "${TARGET} is too small. The ${PROFILE} profile needs ${MIN_DISK_GIB} GiB."
    else
        break
    fi
done

echo ""
while true; do
    ask TARGET_HOSTNAME "Hostname (default: zernel): "
    TARGET_HOSTNAME="${TARGET_HOSTNAME:-zernel}"
    if [[ "$TARGET_HOSTNAME" =~ ^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?$ ]]; then
        break
    fi
    invalid "Use lowercase letters, digits and hyphens, at most 63 characters."
done

while true; do
    ask USERNAME "User name: "
    if [[ ! "$USERNAME" =~ ^[a-z_][a-z0-9_-]{0,31}$ ]]; then
        invalid "Start with a lowercase letter, then lowercase letters, digits, - or _."
    elif [ "$(id -u "$USERNAME" 2> /dev/null || echo 1000)" -lt 1000 ] ||
        { ! id -u "$USERNAME" > /dev/null 2>&1 && getent group "$USERNAME" > /dev/null; }; then
        # A system account, or a system group such as "audio" or "sudo".
        invalid "${USERNAME} is reserved for the system."
    else
        break
    fi
done

while true; do
    ask PASSWORD "Password for ${USERNAME}: " silent
    ask PASSWORD_AGAIN "Password again: " silent
    if [ -z "$PASSWORD" ]; then
        invalid "The password cannot be empty."
    elif [ "$PASSWORD" != "$PASSWORD_AGAIN" ]; then
        invalid "The passwords do not match."
    else
        break
    fi
done
unset PASSWORD_AGAIN

echo ""
echo "Ready to install:"
echo "  Profile:   ${PROFILE}"
echo "  Disk:      ${TARGET} ($(lsblk -d -n -o SIZE,MODEL "$TARGET" | sed -e 's/^ *//' -e 's/ *$//'))"
echo "  Hostname:  ${TARGET_HOSTNAME}"
echo "  User:      ${USERNAME}"
echo ""
echo "WARNING: ALL DATA on ${TARGET} will be erased!"
ask CONFIRM "Type 'yes' to continue: "
if [ "$CONFIRM" != "yes" ]; then
    echo "Installation cancelled."
    exit 0
fi

INSTALL_STARTED=1
# From here on, turn an interruption (Ctrl+C, a closed terminal, kill) into
# a normal exit, so that the cleanup always runs and says what happened.
# bash acts on these once the command it is waiting for has ended, and
# Ctrl+C ends that command as well. Not set earlier: at a question, Ctrl+C
# must stop the installer at once.
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

# ============================================================
# Step 2: Partitioning
# ============================================================
step "Partitioning ${TARGET}..."
# GPT with a BIOS boot partition and an EFI system partition, so the disk
# starts on both firmware types.
wipefs -a -q "$TARGET"
parted -s "$TARGET" mklabel gpt
parted -s "$TARGET" mkpart bios 1MiB 2MiB
parted -s "$TARGET" set 1 bios_grub on
parted -s "$TARGET" mkpart EFI fat32 2MiB 514MiB
parted -s "$TARGET" set 2 esp on
parted -s "$TARGET" mkpart zernel ext4 514MiB 100%
partprobe "$TARGET"
udevadm settle

# Partition names differ by disk type (sda2, nvme0n1p2), so ask the kernel.
mapfile -t PARTITIONS < <(lsblk -l -n -o PATH,TYPE "$TARGET" | awk '$2 == "part" {print $1}')
[ "${#PARTITIONS[@]}" -eq 3 ] || die "Expected 3 partitions on ${TARGET}, found ${#PARTITIONS[@]}."
ESP_PART="${PARTITIONS[1]}"
ROOT_PART="${PARTITIONS[2]}"

echo "  Formatting ${ESP_PART} and ${ROOT_PART}..."
wipefs -a -q "$ESP_PART" "$ROOT_PART"
mkfs.fat -F 32 -n ZERNEL-EFI "$ESP_PART" > /dev/null
mkfs.ext4 -q -F -L zernel "$ROOT_PART"

# ============================================================
# Step 3: Base system
# ============================================================
step "Installing the base system..."
mkdir -p "$MOUNT"
TARGET_MOUNTED=1
mount "$ROOT_PART" "$MOUNT"
mkdir -p "$MOUNT/boot/efi"
mount "$ESP_PART" "$MOUNT/boot/efi"

debootstrap --arch=amd64 --force-check-sig --keyring="$ARCHIVE_KEYRING" \
    --components="${COMPONENTS// /,}" --include=ca-certificates \
    "$SUITE" "$MOUNT" "$MIRROR" < /dev/null

# ============================================================
# Step 4: System configuration
# ============================================================
step "Configuring the system..."
# Mounts are private in this namespace, so unmounting these copies later
# leaves the live session's own /dev and /sys alone.
mount --rbind /dev "$MOUNT/dev"
mount -t proc proc "$MOUNT/proc"
mount --rbind /sys "$MOUNT/sys"

# No service may start inside the target while packages are installed.
cat > "$MOUNT/usr/sbin/policy-rc.d" << 'EOF'
#!/bin/sh
exit 101
EOF
chmod 0755 "$MOUNT/usr/sbin/policy-rc.d"

echo "$TARGET_HOSTNAME" > "$MOUNT/etc/hostname"
cat > "$MOUNT/etc/hosts" << EOF
127.0.0.1       localhost
127.0.1.1       ${TARGET_HOSTNAME}

::1             localhost ip6-localhost ip6-loopback
ff02::1         ip6-allnodes
ff02::2         ip6-allrouters
EOF

ROOT_UUID="$(blkid -s UUID -o value "$ROOT_PART")"
ESP_UUID="$(blkid -s UUID -o value "$ESP_PART")"
cat > "$MOUNT/etc/fstab" << EOF
# <file system>  <mount point>  <type>  <options>  <dump>  <pass>
UUID=${ROOT_UUID}  /          ext4  errors=remount-ro  0  1
UUID=${ESP_UUID}  /boot/efi  vfat  umask=0077         0  1
EOF

cat > "$MOUNT/etc/apt/sources.list" << EOF
deb ${MIRROR} ${SUITE} ${COMPONENTS}
deb ${MIRROR} ${SUITE}-updates ${COMPONENTS}
deb ${SECURITY_MIRROR} ${SUITE}-security ${COMPONENTS}
EOF

# ============================================================
# Step 5: Packages
# ============================================================
step "Installing packages (this takes a while)..."
in_target apt-get update
in_target apt-get -y dist-upgrade

# The same lists the live image is built from.
LISTS="$BASE_LISTS"
DEB_NAMES="$ZERNEL_PACKAGES"
PACKAGES=()
for package in $INSTALLED_SYSTEM_PACKAGES; do
    PACKAGES+=("$package")
done
if [ "$PROFILE" = "desktop" ]; then
    LISTS="$LISTS $DESKTOP_LISTS"
    DEB_NAMES="$DEB_NAMES $ZERNEL_DESKTOP_PACKAGES"
else
    for package in $SERVER_NETWORK_PACKAGES; do
        PACKAGES+=("$package")
    done
fi
for list in $LISTS; do
    while IFS= read -r package; do
        PACKAGES+=("$package")
    done < <(read_list "$LIST_DIR/$list.list")
done

# Firmware: whatever the live image has and the mirror still offers. The
# image is built from distro/packages/firmware.list, which leaves out two
# kinds an unattended installation must not depend on: packages that ask the
# user to accept a licence, and packages that fetch firmware from a third
# party while they are installed. Both are refused here as well, in case
# this runs from an image that was built another way.
FIRMWARE_COUNT=0
FIRMWARE_SKIPPED=""
while IFS= read -r package; do
    case "$package" in
        firmware-ipw2x00 | firmware-ivtv | *-installer)
            FIRMWARE_SKIPPED="$FIRMWARE_SKIPPED $package"
            continue
            ;;
    esac
    if in_target apt-cache show --no-all-versions "$package" > /dev/null 2>&1; then
        PACKAGES+=("$package")
        FIRMWARE_COUNT=$((FIRMWARE_COUNT + 1))
    fi
done < <(live_firmware_packages)
echo "  ${#PACKAGES[@]} packages requested, ${FIRMWARE_COUNT} of them firmware"
if [ -n "$FIRMWARE_SKIPPED" ]; then
    echo "  Not installed, add with apt if your hardware needs them:${FIRMWARE_SKIPPED}"
fi

# The Zernel packages come from the live image. apt takes them as local
# files and resolves what they depend on from the mirror.
mkdir -p "${MOUNT}${TARGET_DEB_DIR}"
if [ "$PROFILE" = "desktop" ]; then
    # Everything the desktop image carries, so packages added to the image
    # later are installed without a change here.
    cp "$DEB_DIR"/*.deb "${MOUNT}${TARGET_DEB_DIR}/"
else
    for package in $DEB_NAMES; do
        cp "$(find_deb "$package")" "${MOUNT}${TARGET_DEB_DIR}/"
    done
fi
chmod -R a+rX "${MOUNT}${TARGET_DEB_DIR}"
for deb in "${MOUNT}${TARGET_DEB_DIR}"/*.deb; do
    PACKAGES+=("${TARGET_DEB_DIR}/${deb##*/}")
done

# A trailing "-" tells apt to leave a package out.
for package in $EXCLUDED_PACKAGES; do
    PACKAGES+=("${package}-")
done

# One transaction, with recommended packages, as the live image is built.
in_target apt-get -y install "${PACKAGES[@]}"

echo "en_US.UTF-8 UTF-8" > "$MOUNT/etc/locale.gen"
in_target locale-gen
in_target update-locale LANG=en_US.UTF-8

if [ "$PROFILE" = "desktop" ]; then
    echo "  Setting up the Plasma desktop..."
    # Start the graphical login at boot.
    in_target systemctl enable sddm.service
    in_target systemctl set-default graphical.target
    # KDE's Welcome Center introduces KDE and the base system, not Zernel.
    if in_target dpkg-query -W -f='${Status}' plasma-welcome 2> /dev/null | grep -q '^install ok installed$'; then
        in_target apt-get -y purge plasma-welcome
    fi
    in_target fc-cache -f
else
    in_target systemctl set-default multi-user.target
    # Bring up the wired interfaces found on this machine with DHCP.
    mkdir -p "$MOUNT/etc/network/interfaces.d"
    cat > "$MOUNT/etc/network/interfaces" << 'EOF'
# Network interfaces. See interfaces(5).
source /etc/network/interfaces.d/*

auto lo
iface lo inet loopback
EOF
    {
        echo "# Wired interfaces found by the Zernel installer."
        for interface in $(wired_interfaces); do
            echo ""
            echo "allow-hotplug ${interface}"
            echo "iface ${interface} inet dhcp"
        done
    } > "$MOUNT/etc/network/interfaces.d/zernel"
fi

in_target apt-get clean

# ============================================================
# Step 6: Zernel components
# ============================================================
step "Installing Zernel components..."
# The parts of the live image that are not packages: binaries, services
# and kernel tuning.
for binary in zernel zerneld zernel-scheduler zernel-pqcd; do
    install -D -m 0755 "/usr/local/bin/$binary" "$MOUNT/usr/local/bin/$binary"
done
if [ -e /usr/local/bin/zernel-dashboard ]; then
    install -D -m 0755 /usr/local/bin/zernel-dashboard "$MOUNT/usr/local/bin/zernel-dashboard"
fi

for unit in zerneld zernel-scheduler zernel-dashboard zernel-pqcd ollama; do
    if [ -e "/lib/systemd/system/$unit.service" ]; then
        install -D -m 0644 "/lib/systemd/system/$unit.service" "$MOUNT/lib/systemd/system/$unit.service"
    fi
done
in_target systemctl enable zerneld.service zernel-scheduler.service

# The readiness daemon is started over D-Bus on first use, so it is not
# enabled, only made reachable.
for file in $PQCD_BUS_FILES; do
    install -D -m 0644 "$file" "$MOUNT$file"
done

# Its console, where the target gets the desktop and this image has it.
READINESS_ENTRY=/usr/share/applications/org.dyber.zernel.readiness-center.desktop
if [ "$PROFILE" = "desktop" ] && [ -e /usr/local/bin/zernel-readiness-center ]; then
    install -D -m 0755 /usr/local/bin/zernel-readiness-center "$MOUNT/usr/local/bin/zernel-readiness-center"
    if [ -e "$READINESS_ENTRY" ]; then
        install -D -m 0644 "$READINESS_ENTRY" "$MOUNT$READINESS_ENTRY"
    fi
fi

install -D -m 0644 /etc/sysctl.d/99-zernel.conf "$MOUNT/etc/sysctl.d/99-zernel.conf"
mkdir -p "$MOUNT/etc/zernel"

# The NVIDIA repository is only configured, with its own signing key, as on
# the live image. CUDA is installed from the vendor on demand.
if [ -e /etc/apt/sources.list.d/nvidia-cuda.list ] && [ -e /usr/share/keyrings/nvidia-cuda.gpg ]; then
    install -D -m 0644 /usr/share/keyrings/nvidia-cuda.gpg "$MOUNT/usr/share/keyrings/nvidia-cuda.gpg"
    install -D -m 0644 /etc/apt/sources.list.d/nvidia-cuda.list "$MOUNT/etc/apt/sources.list.d/nvidia-cuda.list"
fi

# ============================================================
# Step 7: Boot loader
# ============================================================
step "Installing the boot loader..."
mkdir -p "$MOUNT/etc/default/grub.d"
cat > "$MOUNT/etc/default/grub.d/zernel.cfg" << 'EOF'
# Zernel boot menu defaults, written by the Zernel installer.
GRUB_DISTRIBUTOR="Zernel"
# No background image: the default one carries the base system's artwork.
GRUB_BACKGROUND=""
EOF

# BIOS: boot code in the BIOS boot partition.
in_target grub-install --target=i386-pc "$TARGET"
# UEFI: the fallback path every firmware looks for, so the disk starts even
# when the firmware has no boot entry for it.
in_target grub-install --target=x86_64-efi --efi-directory=/boot/efi \
    --bootloader-id=zernel --no-uefi-secure-boot --removable --no-nvram
# Keep the fallback path current when the boot loader package is upgraded.
echo "grub-efi-amd64 grub2/force_efi_extra_removable boolean true" |
    in_target_stdin debconf-set-selections
# UEFI: the Zernel directory, which upgrades of the boot loader package
# refresh.
if [ "$FIRMWARE" = "UEFI" ]; then
    # With a named boot entry in the firmware. Some firmware refuses it, and
    # the fallback path above still works then.
    in_target grub-install --target=x86_64-efi --efi-directory=/boot/efi \
        --bootloader-id=zernel --no-uefi-secure-boot ||
        echo "  WARNING: the firmware did not accept a boot entry. The disk still starts through the fallback path."
else
    # Started in BIOS mode: the firmware's boot entries cannot be reached.
    in_target grub-install --target=x86_64-efi --efi-directory=/boot/efi \
        --bootloader-id=zernel --no-uefi-secure-boot --no-nvram
fi
in_target update-grub

# ============================================================
# Step 8: User account
# ============================================================
step "Creating the user account..."
USER_GROUPS="sudo"
for group in audio video plugdev netdev cdrom dip users bluetooth lpadmin scanner; do
    if grep -q "^${group}:" "$MOUNT/etc/group"; then
        USER_GROUPS="${USER_GROUPS},${group}"
    fi
done
in_target useradd -m -s /bin/bash -G "$USER_GROUPS" "$USERNAME"
printf '%s:%s\n' "$USERNAME" "$PASSWORD" | in_target_stdin chpasswd
unset PASSWORD
echo "  ${USERNAME} can administer the system with sudo. The root account has no password."

# ============================================================
# Step 9: Verification
# ============================================================
step "Verifying the installation..."

fail() {
    die "Installation check failed: $*"
}

# One field of the installed system's os-release.
os_release() {
    (
        # shellcheck disable=SC1091
        . "$MOUNT/etc/os-release"
        eval "printf '%s' \"\${$1:-}\""
    )
}

# The installed system must identify itself as Zernel, as the live image
# does (distro/iso/hooks/04-zernel-branding.hook.chroot).
[ "$(os_release ID)" = "zernel" ] ||
    fail "/etc/os-release ID is '$(os_release ID)', expected 'zernel'"
[ "$(os_release NAME)" = "Zernel" ] ||
    fail "/etc/os-release NAME is '$(os_release NAME)', expected 'Zernel'"
# Third-party installers recognise a compatible system by these two.
[ "$(os_release ID_LIKE)" = "debian" ] || fail "/etc/os-release ID_LIKE must stay 'debian'"
[ -n "$(os_release VERSION_CODENAME)" ] || fail "/etc/os-release VERSION_CODENAME must be set"

for file in /etc/issue /etc/issue.net /etc/motd; do
    [ -e "${MOUNT}${file}" ] || fail "${file} is missing"
    if grep -qi debian "${MOUNT}${file}"; then
        fail "${file} still names the base distribution"
    fi
done
grep -q Zernel "$MOUNT/etc/issue" || fail "/etc/issue does not say Zernel"
[ "$(readlink "$MOUNT/etc/dpkg/origins/default")" = "zernel" ] ||
    fail "the dpkg vendor is not Zernel"

for package in $DEB_NAMES; do
    in_target dpkg-query -W -f='${Status}\n' "$package" 2> /dev/null |
        grep -q '^install ok installed$' || fail "${package} is not installed"
done

# The boot menu carries the Zernel name, and the disk starts on both
# firmware types.
grep -q "^menuentry 'Zernel " "$MOUNT/boot/grub/grub.cfg" ||
    fail "the boot menu has no Zernel entry"
if grep -E "^[[:space:]]*(menuentry|submenu) " "$MOUNT/boot/grub/grub.cfg" | grep -qi debian; then
    fail "the boot menu still names the base distribution"
fi
[ -e "$MOUNT/boot/efi/EFI/BOOT/BOOTX64.EFI" ] || fail "the UEFI boot loader is missing"
[ -e "$MOUNT/boot/grub/i386-pc/core.img" ] || fail "the BIOS boot loader is missing"
[ -x "$MOUNT/usr/local/bin/zernel" ] || fail "the zernel command is missing"
in_target id "$USERNAME" > /dev/null 2>&1 || fail "user ${USERNAME} was not created"

if [ "$PROFILE" = "desktop" ]; then
    in_target systemctl is-enabled sddm.service > /dev/null 2>&1 ||
        fail "the graphical login is not enabled"
    [ "$(in_target systemctl get-default)" = "graphical.target" ] ||
        fail "the system does not start the desktop by default"
    [ -x "$MOUNT/usr/bin/startplasma-wayland" ] || fail "the Plasma session is missing"
    [ -f "$MOUNT/usr/share/plasma/look-and-feel/org.dyber.zernel.lattice/metadata.json" ] ||
        fail "the Zernel Lattice Glass theme is missing"
    grep -q '^LookAndFeelPackage=org.dyber.zernel.lattice$' "$MOUNT/etc/xdg/kdeglobals" ||
        fail "the Zernel Lattice Glass theme is not the default"
    if in_target dpkg-query -W -f='${Status}\n' plasma-welcome 2> /dev/null |
        grep -q '^install ok installed$'; then
        fail "plasma-welcome is still installed"
    fi
    in_target fc-match sans-serif family | grep -qx Selawik ||
        fail "Selawik is not the default interface font"
fi

echo "  $(os_release PRETTY_NAME)"
echo "  Release identity and boot loader verified"

INSTALL_DONE=1
release_target || die "Could not unmount ${MOUNT}. Restart with: sudo systemctl reboot"

echo ""
echo "╔═══════════════════════════════════════╗"
echo "║  Installation complete!               ║"
echo "║  Remove installation media and reboot.║"
echo "╚═══════════════════════════════════════╝"
echo ""
echo "After reboot, log in as ${USERNAME}:"
echo "  zernel doctor            verify your environment"
echo "  zernel watch             GPU monitoring dashboard"
echo "  zernel install --list    ML tools you can add (PyTorch, Ollama, Jupyter, ...)"
