# Updates

> Copyright (C) 2026 Dyber, Inc.

A Zernel machine is updated with apt, as its base distribution is, from
three places:

| Repository | What comes from it | Signed with |
|---|---|---|
| The base distribution's mirror | Everything that is not Zernel's own | Its own keys |
| Zernel's repository, `https://apt.dyber.org`, suite `preview` | zernel and its services, Zernel ML Studio, the desktop, the Readiness Center, the Zernel fonts | Ed25519, checked by apt, and ML-DSA-65, checked by Zernel after the update |
| VSCodium's repository, `https://download.vscodium.com/debs` | The editor under Zernel ML Studio | VSCodium's key |

```bash
sudo apt update
sudo apt upgrade
```

The desktop's own update notices use the same repositories.

## Zernel's repository

It is set up by the `zernel-archive` package (distro/zernel-archive):
the source entry, the Ed25519 key apt checks the index with, the ML-DSA
public key, and the user name and password the repository asks for. The
repository is not public: every Zernel image carries that password, so
that it can fetch updates, and nobody else can read it.

Every package of a build carries the build in its version, for example
`0.1.0+20261116T182326Z`. The repository holds the packages of the newest
published build only: an update brings everything to that build.

**The second signature.** After every `apt update`,
`/usr/lib/zernel-archive/check-mldsa` fetches the ML-DSA signature of the
index apt has just taken and checks it with `zernel pqc verify`. When it
cannot be fetched or does not hold, the update ends with an error that
says why, and nothing from Zernel's repository is offered until an update
brings an index whose signature holds. The index that passed is kept with
its signature in `/var/lib/zernel-archive`. When apt could not reach the
repository (the machine is offline, say) it keeps the index it had, and
that index is checked again against the kept signature, so the Zernel
packages stay on offer. apt's own check, the Ed25519 one, is the usual one
for every repository; the post-quantum check is Zernel's, added after it.

Not tried: whether the desktop's software centre (PackageKit) runs apt's
hooks, and so the ML-DSA check, when it updates.

## The editor

Zernel ML Studio is VSCodium with Zernel's extensions. VSCodium's own
repository brings new versions of the editor as VSCodium publishes them,
and the `zernel-ml-studio` package gives each new version the Zernel ML
Studio name and pictures again (a trigger runs
`/usr/lib/zernel-ml-studio/name-editor`). Its settings stay in
`~/.config/VSCodium`.

## Going back

The repository has no older builds. To go back to an earlier build, start
or install that build's image.

## What is kept across updates

The records of each user are files in `~/.zernel`: the runs
(`experiments/experiments.db` and a folder for each run), the saved
models (`models/registry.json` and their folders), the keys of
`zernel pqc` (`pqc/`), and the ML tools `zernel install` added. Updates do
not touch them. A newer zernel reads what an older one wrote; a field it
adds is missing from older records and treated as not known.

## The kernel

The kernel comes from the base distribution's mirror. The Zernel sysctl
settings (`/etc/sysctl.d/99-zernel.conf`) apply to every kernel at boot.
