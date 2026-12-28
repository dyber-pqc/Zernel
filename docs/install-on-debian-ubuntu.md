# Zernel's tools on Debian and Ubuntu

> Copyright (C) 2026 Dyber, Inc.

The `zernel` command, Zernel ML Studio and the Zernel look for KDE Plasma
come as Debian packages from Zernel's own apt repository,
`https://apt.dyber.org`. The same packages that update a Zernel machine
install on a Debian or Ubuntu system that is already running, without
reinstalling it.

## What works where

The `zernel` command uses OpenSSL 3's library, version 3.5 or later
(`libssl3t64`), for ML-DSA and ML-KEM, and that decides which releases it
installs on.

| | Debian 13 | Ubuntu 26.04 LTS | Ubuntu 26.10 | Ubuntu 24.04 LTS |
|---|---|---|---|---|
| OpenSSL of the release | 3.5 | 3.5 | 4.0, and 3.5 next to it | 3.0 |
| `zernel`: runs, experiments, models, post-quantum signing and encryption, remote machines | Works | Works | Works | Does not install |
| The ML-DSA check of the repository (`zernel-archive`) | Works | Works | Works | Does not install |
| Zernel ML Studio | Installs | Not tried | Not tried | Does not install |
| The Zernel look for KDE Plasma | Installs, on Plasma 6.3 | Not tried | Not tried | Not tried |

"Works" was tested on a clean install of each release: adding the
repository as below, `apt update` with both of its signatures, and the
`zernel` commands of a first day (a key, a signed and an encrypted file, a
recorded run, a signed model, a remote machine added). Zernel ML Studio
and the Plasma look were installed on Debian 13 with KDE Plasma 6.3; the
desktop was not started in that test.

On Ubuntu 26.10, `zernel` brings OpenSSL 3.5's library (`libssl3t64`)
next to the release's own OpenSSL 4.0. A later release that no longer
carries it cannot install `zernel`.

On Ubuntu 24.04 apt refuses before it installs anything:

```
zernel-cli : Depends: libssl3t64 (>= 3.5) but 3.0.13-0ubuntu3.18 is to be installed
```

The Readiness Center and its service, `zernel-pqcd`, were not tried
outside a Zernel image.

## Before you start

You need two things from Dyber, Inc.:

- **The password** of the repository. The repository is not public: its
  user name is `zernel`, and the password comes with your access.
- **The repository's key**, `zernel-archive-keyring.pgp`, the Ed25519 key
  apt checks the repository's index with. It comes with the password.
  Check it before you use it:

  ```bash
  gpg --show-keys zernel-archive-keyring.pgp
  ```

  The fingerprint must be `62E0 CD4B 5EC9 1B27 8A13  675E 19B4 2818 6935 4D45`.

## Add the repository

All as root (or with `sudo`). Three files: the key, the source, and the
password.

```bash
# The key
install -d -m 0755 /etc/apt/keyrings
install -m 0644 zernel-archive-keyring.pgp /etc/apt/keyrings/zernel-archive-keyring.pgp

# The source
cat > /etc/apt/sources.list.d/zernel.sources << 'EOF'
Types: deb
URIs: https://apt.dyber.org
Suites: preview
Components: main
Signed-By: /etc/apt/keyrings/zernel-archive-keyring.pgp
EOF

# The password, readable by root only. Put yours in place of PASSWORD.
install -m 0600 /dev/null /etc/apt/auth.conf.d/zernel.conf
printf 'machine apt.dyber.org login zernel password %s\n' 'PASSWORD' > /etc/apt/auth.conf.d/zernel.conf

apt update
```

Any file name in `/etc/apt/auth.conf.d` will do, and so will the form of
`apt_auth.conf(5)` with `machine`, `login` and `password` on lines of
their own.

## Install

```bash
apt install zernel-archive zernel-cli
```

Install `zernel-archive` first or together with the others, and keep it:
it adds the second, post-quantum check of the repository (below). Your
source and password files stay as you wrote them: the package adds no
second source when the machine has one already, never carries or writes a
password, and asks nothing while it is installed. Versions up to
0.1.0+20261228T015527Z carried the password in the package; later ones
delete those old copies from apt's download cache.

Other packages, by what you want:

| Package | What it is | Needs |
|---|---|---|
| `zernel-cli` | The `zernel` command: runs, experiments, models, data, ML tools, signatures | OpenSSL 3's library, 3.5 or later (`libssl3t64`) |
| `zernel-archive` | The repository's ML-DSA check | `zernel-cli` |
| `zernel-ml-studio` | Zernel ML Studio, the VSCodium editor with the Zernel extensions | VSCodium's repository (below), `zernel-cli` |
| `zernel-desktop-theme` | The Lattice Glass look for KDE Plasma 6: color schemes, wallpaper, global theme, widget style and icons | KDE Plasma 6 to be of use |
| `zernel-plasma-widgets` | The Zernel launcher, taskbar styles and GPU monitor for Plasma | KDE Plasma 6 |
| `zernel-desktop-settings` | Makes the Zernel look the default for new users | KDE Plasma 6 |

Not for a system you did not install from a Zernel image:

| Package | Why |
|---|---|
| `zernel-release` | It makes a Debian 13 system into Zernel (os-release, login banners, dpkg vendor). It refuses any other system. Nothing else needs it |
| `zernel-scheduler` | Zernel's CPU scheduling policy (`docs/scheduler.md`), off until it is switched on with `zernel sched on`. It needs a kernel with sched_ext: Debian 13's own 6.12 kernel has none, and Zernel's images run the kernel from trixie-backports for it. `zernel sched status` says whether this kernel can run it. Not tried outside a Zernel image |
| `zerneld` | Optional. It reports the GPU memory that `zernel watch` and ML Studio show. On a machine with the NVIDIA driver its service starts at boot and answers this machine only, on ports 9091 and 9092 of 127.0.0.1; other machines need a token (`docs/configuration.md`) |

## The two signatures

apt checks the repository's index with its Ed25519 signature, as it checks
every repository. The index is signed a second time with ML-DSA-65
(FIPS 204), which apt cannot check. `zernel-archive` checks it after every
`apt update` with `zernel pqc verify`. When that signature is missing or
does not hold, nothing from apt.dyber.org is offered until an update
brings an index whose signature holds, and `apt update` ends with an error
that says why:

```
Zernel updates refused: the ML-DSA signature of https://apt.dyber.org/dists/preview does not hold (...).
Nothing from apt.dyber.org is offered until an update brings an index whose ML-DSA signature holds.
```

Without `zernel-archive` only the Ed25519 signature is checked.

## Zernel ML Studio

ML Studio is VSCodium with the Zernel extensions. Add VSCodium's own
repository first, the way VSCodium's instructions say
(https://vscodium.com), so that apt finds the `codium` package. Then:

```bash
apt install zernel-ml-studio
```

The package leaves VSCodium's source as you set it up and adds no second
one. It makes the VSCodium of the machine into Zernel ML Studio for every
user: its name, its launcher, its pictures and its look. Removing
`zernel-ml-studio` gives VSCodium back its own.

## Remove

```bash
apt purge zernel-archive zernel-cli
rm -f /etc/apt/sources.list.d/zernel.sources /etc/apt/keyrings/zernel-archive-keyring.pgp /etc/apt/auth.conf.d/zernel.conf
apt update
```

The source, key and password you wrote stay until you take them out. While
the source is there and `zernel-archive` is removed but not purged, every
`apt update` says that the index was checked with Ed25519 only.

Your own files are kept: runs and experiments in `~/.zernel`, keys in
`~/.zernel/pqc`, models in the model registry.
