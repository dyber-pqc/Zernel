# Zernel's apt repository

The `zernel-archive` package adds Zernel's own apt repository to a Zernel
machine, so that apt and the desktop's updates bring new versions of the
Zernel packages: zernel and its services, Zernel ML Studio, the desktop.

| File | On the machine | What it is |
|---|---|---|
| `apt/zernel.sources` | `/etc/apt/sources.list.d/` | The repository: `https://apt.dyber.org`, suite `preview`, component `main` |
| `keys/zernel-archive-keyring.pgp` | `/usr/share/keyrings/` | The Ed25519 key apt checks the index with. Fingerprint `62E0 CD4B 5EC9 1B27 8A13  675E 19B4 2818 6935 4D45` |
| `keys/zernel-apt-mldsa.pub.pem` | `/usr/share/zernel-archive/` | The ML-DSA-65 public key (zernel pqc) the index is signed with as well |
| `lib/check-mldsa` | `/usr/lib/zernel-archive/` | Run by apt after every update: fetches `InRelease.zernel-sig` and checks it with `zernel pqc verify`. When it cannot be fetched or does not hold, the repository's index is removed and the update ends with an error. The index that passed is kept with its signature in `/var/lib/zernel-archive`, so that an update which could not reach the repository checks the same index again without fetching |
| `apt/50zernel-mldsa` | `/etc/apt/apt.conf.d/` | Tells apt to run the check |
| (made at build) | `/etc/apt/auth.conf.d/zernel.conf` | The user name and password the repository asks for. The image build passes the file that holds the password in `ZERNEL_APT_PASSWORD_FILE` |

The private keys and the password are not in the source tree. They are
kept outside it, and `distro/scripts/build-apt-repo.sh` signs a repository
with them.

What is and is not claimed: apt itself checks only the Ed25519 signature.
A post-quantum OpenPGP signature that apt checks itself was not tried. The
ML-DSA check is Zernel's own, run after the update, and it is what keeps a
forged index out when the Ed25519 key alone would let it in. Updates
through the desktop's software centre were not tried with it: whether
PackageKit runs apt's hooks was not checked.
