# Updates of the editor

`vscodium.sources` adds VSCodium's own apt repository, so that apt and the
desktop's updates bring new versions of the editor as VSCodium publishes
them. The package keeps it in `/usr/share/zernel-ml-studio` and its
postinst copies it to `/etc/apt/sources.list.d/` only when no other source
names VSCodium's repository: on a system where VSCodium was set up by its
own instructions, that source stays the only one. ML Studio gives each new version its name and icon again
(`lib/name-editor`, run by a trigger of the package).

`vscodium-archive-keyring.asc` is VSCodium's signing key as vscodium.com
points to it (https://gitlab.com/paulcarroty/vscodium-deb-rpm-repo,
`pub.gpg`). Its primary fingerprint is
`1302 DE60 2318 89FE 1EBA  CADC 5467 8CF7 5A27 8D9C`, and on 2026-11-16
the InRelease of https://download.vscodium.com/debs (suite `vscodium`)
was checked with `sqv` to be signed by it, and a changed copy refused.
SHA-256 of the file: dbdfd9af3b83b72a24c89160ce7638418142e2cf4736ab53e5061e10070f13c1.

When VSCodium changes its key, replace the file and check it the same way.
