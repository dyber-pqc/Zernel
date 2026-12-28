# Installation Guide

> Copyright (C) 2026 Dyber, Inc.

## Building from Source

### Prerequisites

| Tool | Version | Purpose |
|------|---------|---------|
| Rust | 1.80+ stable | Build all Zernel crates |
| OpenSSL, with `libssl-dev` and `pkg-config` | 3.0+ to build and run; 3.5+ for `zernel pqc` | Signatures and encryption. Zernel itself ships 3.5 |
| Python | 3.10+ | ML framework stack |
| Git | 2.x+ | Version control, experiment tracking |

**Linux-only** (for full BPF features):
| Tool | Version | Purpose |
|------|---------|---------|
| clang/llvm | 14+ | BPF program compilation |
| libelf-dev | -- | ELF parsing for BPF |
| linux-headers | 6.12+ | Kernel headers for BPF |
| bpftool | -- | BPF program management |

### Build Steps

```bash
# Install Rust
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source ~/.cargo/env

# Clone the repository
git clone https://github.com/dyber-pqc/Zernel.git
cd Zernel

# Build all components (release mode)
cargo build --workspace --release

# Verify the build
cargo test --workspace
```

### Install the CLI

```bash
# Install the zernel binary to ~/.cargo/bin/
cargo install --path zernel-cli

# Verify
zernel --version
zernel doctor
```

### Install zerneld (Observability Daemon)

```bash
# Copy binary to system path
sudo cp target/release/zernel-ebpf /usr/local/bin/zerneld

# On a machine with the NVIDIA driver: reports this machine's GPU memory
sudo zerneld

# Without a GPU, to develop against invented figures, labelled as such
zerneld --simulate
```

### The Scheduling Policy

It needs a kernel with sched_ext and scx_layered, which Zernel's images and
the `zernel-scheduler` and `zernel-scx-layered` packages bring. Built from
source it runs as:

```bash
bash distro/scripts/build-scx.sh /tmp/scx /tmp/scx-cache
sudo target/release/zernel-scheduler --scx-layered /tmp/scx/scx_layered \
    --layers zernel-scheduler/layers.json
```

See [scheduler.md](scheduler.md).

## Cross-Platform Development

BPF compilation is gated behind a Cargo feature flag. On macOS and Windows, the crates build and test in userspace-only mode:

```bash
# Works on macOS, Windows, Linux
cargo build --workspace
cargo test --workspace

# Linux-only: build with BPF support
cargo build --workspace --features bpf
```

## Hardware Requirements

### Minimum (Development)

- Any x86_64 CPU
- 8 GB RAM
- Any NVIDIA GPU (for testing CUDA detection)

### Recommended (Production)

| Component | Specification |
|-----------|--------------|
| CPU | AMD EPYC or Intel Xeon (dual socket for NUMA testing) |
| RAM | 256 GB+ |
| GPU | NVIDIA A100 80GB SXM or H100 NVLink |
| Network | Mellanox InfiniBand HDR or 100GbE RoCE |
| Storage | NVMe SSD (for dataset I/O) |

### Tested Hardware

| Hardware | Status |
|----------|--------|
| NVIDIA A100 80GB SXM | Full test suite |
| NVIDIA H100 NVLink | Full test suite |
| NVIDIA RTX 4090 | Basic tests |
| AMD EPYC (dual socket) | NUMA tests |

## Installing Zernel from the ISO

The Zernel ISO starts a live session. From there, `zernel-disk-install` puts
Zernel on a disk. The installed system matches the live image it was
installed from: the same base release and packages, the Zernel release
identity, and on the desktop image the KDE Plasma 6 desktop with the Zernel
Lattice Glass look.

### Build the ISO

The ISO is built in Docker, from Linux, macOS or Windows:

```bash
docker build -f distro/iso/Dockerfile.iso-builder -t zernel-iso-builder .

# Desktop image (KDE Plasma 6)
docker run --rm --privileged -e ZERNEL_PROFILE=desktop \
    -v "$(pwd)/output:/output" zernel-iso-builder

# Server image (no graphical interface)
docker run --rm --privileged -e ZERNEL_PROFILE=server \
    -v "$(pwd)/output:/output" zernel-iso-builder
```

The image appears as `output/zernel-<version>-<profile>-amd64.iso`. Write it
to a USB stick (this erases the stick):

```bash
sudo dd if=output/zernel-0.1.0-desktop-amd64.iso of=/dev/sdX bs=4M status=progress
```

### What you need

| Requirement | Detail |
|-------------|--------|
| Computer | 64-bit x86 (amd64), started in UEFI or legacy BIOS mode |
| Secure Boot | Turned off. Zernel does not support Secure Boot yet. |
| Disk | A whole disk, which is erased: 20 GiB or more for the desktop profile (the system uses about 8 GiB), 10 GiB or more for the server profile (about 4 GiB). Allow much more for ML tools, models and data. |
| Network | A working connection in the live session. The installer downloads about 2 GB for the desktop profile and 1 GB for the server profile from `deb.debian.org` and `security.debian.org`, and verifies the package signatures. |
| Time | About 30 minutes for the desktop profile and 15 minutes for the server profile on a fast connection (measured in a virtual machine). |

### Run the installer

Start the computer from the ISO and choose **Start Zernel**. On the desktop
image, open Konsole (Ctrl+Alt+T). Then run:

```bash
sudo zernel-disk-install
```

The installer checks the live environment and the network connection, then
asks every question before it changes anything:

1. **Profile** (desktop image only): `1` for server, `2` for desktop. The
   server image installs the server profile.
2. **Disk** to install to, for example `sda` or `nvme0n1`. The disk that
   holds the live image is not offered.
3. **Hostname** (default: `zernel`).
4. **User name** and **password** for the first user.
5. A summary. Type `yes` to erase the disk and install.

The rest runs without further questions:

1. Partitions the disk (GPT): a BIOS boot partition, a 512 MiB EFI system
   partition and one ext4 partition for the system.
2. Installs the base system and the package lists the ISO was built from
   (`distro/packages/`), with package signatures verified.
3. Installs the Zernel packages carried on the ISO: `zernel-release` and
   `fonts-selawik` for every profile, plus the desktop theme, widgets and
   default settings for the desktop profile. The desktop profile also gets
   Zernel ML Studio, which the ISO carries as three packages: the VSCodium
   editor, the Zernel extensions for it, and Python and notebook support
   ([ml-studio.md](ml-studio.md)).
4. Installs the firmware and CPU microcode packages that the live image
   has: the ones named in `distro/packages/firmware.list`. That list leaves
   out firmware that Zernel may not pass on, such as packages that ask you
   to accept a licence (`firmware-ipw2x00`, `firmware-ivtv`) and packages
   that download firmware from third parties (`firmware-b43-installer`).
   Add those with `apt` afterwards if your hardware needs them.
5. Copies the Zernel components: the `zernel` CLI, `zerneld`,
   `zernel-scheduler`, `zernel-dashboard`, their services and the kernel
   tuning in `/etc/sysctl.d/99-zernel.conf`.
6. Installs the GRUB boot loader for both UEFI and legacy BIOS, under the
   Zernel name. The disk then starts in either mode, whichever mode the
   live session was started in.
7. Creates the first user, who administers the system with `sudo`. The
   root account has no password.
8. Checks the result: `/etc/os-release` must report `ID=zernel`, and on the
   desktop profile the graphical login and the Zernel Lattice Glass theme
   must be in place.

When it reports **Installation complete**, remove the installation medium and
restart:

```bash
sudo systemctl reboot
```

The desktop profile starts the graphical login. The server profile starts a
text console and an SSH server, and brings up the wired network interfaces
found during installation with DHCP.

### After installation

```bash
zernel doctor            # verify your environment
zernel install --list    # ML tools you can add (PyTorch, Ollama, Jupyter, ...)
zernel install pytorch   # install one of them
```

No ML tools are installed with the system. Each user adds the ones they
want with `zernel install`, which keeps them in a Python environment of
that user and needs no administrator rights ([cli.md](cli.md#ml-tools-zernel-install)).

The NVIDIA CUDA package repository is configured, as on the live image, but
nothing from it is installed. Install the NVIDIA driver and CUDA from it on
machines with an NVIDIA GPU.

The system starts with the `en_US.UTF-8` locale, the UTC time zone and a US
keyboard layout. Change them in System Settings on the desktop. On the
server, `sudo dpkg-reconfigure locales tzdata` changes the locale and the
time zone.

### Scripted installation

The installer reads its answers from standard input, one per line, in the
order of the questions above: profile (desktop image only), disk, hostname,
user name, password, password again, `yes`. A wrong answer stops a scripted
run instead of asking again.

```bash
# answers.txt holds a password: keep it readable by you only
sudo zernel-disk-install < answers.txt
```

### Limits

- The whole disk is used. There is no dual boot, no disk encryption, no
  LVM or RAID setup and no swap space.
- Secure Boot is not supported.
- Only 64-bit x86 (amd64) is supported.

### `zernel-disk-install` and `zernel install`

These are two different commands. `zernel-disk-install` installs the
operating system on a disk. `zernel install <tool>` adds ML tools for the
user who runs it.
