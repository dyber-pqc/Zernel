# Zernel's apt repository

The `zernel-archive` package adds Zernel's own apt repository to a Zernel
machine, so that apt and the desktop's updates bring new versions of the
Zernel packages: zernel and its services, Zernel ML Studio, the desktop.
On another Debian or Ubuntu system, where a person adds the repository by
hand first (`docs/install-on-debian-ubuntu.md`), it adds the ML-DSA check
and leaves their source as it is.

| File | On the machine | What it is |
|---|---|---|
| `apt/zernel.sources` | `/usr/share/zernel-archive/`, copied to `/etc/apt/sources.list.d/` | The repository: `https://apt.dyber.org`, suite `preview`, component `main`. The postinst copies it into apt's sources only when no other source names apt.dyber.org, so a source added by hand is never doubled. It is not a dpkg configuration file: a file of that name written before the package came is left alone without a question. Purging the package takes it out again only if the package wrote it and it is unchanged |
| `keys/zernel-archive-keyring.pgp` | `/usr/share/keyrings/` | The Ed25519 key apt checks the index with. Fingerprint `62E0 CD4B 5EC9 1B27 8A13  675E 19B4 2818 6935 4D45` |
| `keys/zernel-apt-mldsa.pub.pem` | `/usr/share/zernel-archive/` | The ML-DSA-65 public key (zernel pqc) the index is signed with as well |
| `lib/check-mldsa` | `/usr/lib/zernel-archive/` | Run by apt after every update: for every index apt holds from apt.dyber.org, whichever source file named it, fetches `InRelease.zernel-sig` and checks it with `zernel pqc verify`. When one cannot be fetched or does not hold, or apt took an index without InRelease, the repository's indexes are removed and the update ends with an error. The index that passed is kept with its signature in `/var/lib/zernel-archive`, so that an update which could not reach the repository checks the same index again without fetching |
| `apt/50zernel-mldsa` | `/etc/apt/apt.conf.d/` | Tells apt to run the check. Left behind when the package is removed but not purged, it then says on every update that the index was checked with Ed25519 only |
| (written by the image build) | `/etc/apt/auth.conf.d/zernel.conf` | The user name and password the repository asks for, readable by root only. It is not in this package: a .deb stays in apt's download cache, which every user can read, and versions up to 0.1.0+20261228T015527Z carried it there (the postinst of later versions deletes those cached copies). The image build writes the file from `ZERNEL_APT_SECRETS`; on another system a person adds it by hand. On purge it is taken out only if the image wrote it and it is unchanged |

The private keys and the password are not in the source tree. They are
kept outside it, and `distro/scripts/build-apt-repo.sh` signs a repository
with them.

What is and is not claimed: apt itself checks only the Ed25519 signature.
A post-quantum OpenPGP signature that apt checks itself was not tried. The
ML-DSA check is Zernel's own, run after the update, and it is what keeps a
forged index out when the Ed25519 key alone would let it in. PackageKit
(the desktop's software centre, `pkcon refresh`) runs apt's hooks, so the
check runs there too.
