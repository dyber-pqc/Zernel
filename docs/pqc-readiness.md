# Post-quantum readiness: the scan and the fixes

Copyright (C) 2026 Dyber, Inc.

`zernel-pqcd` looks at the cryptography of the machine it runs on and says, for each part, whether a large quantum computer could break it. Where Zernel can change that today it offers a fix, and every fix can be taken out again.

It is what `zernel pqc scan` talks to, and what the Readiness Center and Crypto Inventory apps are built on.

## What it is for, and what it is not

The scan reports what it measured: settings as the programs themselves print them, keys and certificates as they are on disk. It is not a certification, and a score of 100 does not mean a machine meets CNSA 2.0, FIPS 140-3 or any other standard.

It scans this machine only. It does not probe the network or other hosts.

## What is checked

| Finding | What is looked at | Protected when |
|---|---|---|
| `ssh.server.kex` | The key exchanges in `sshd -T` | Only hybrid key exchange is accepted |
| `ssh.client.kex` | The key exchanges in `ssh -G` | Only hybrid key exchange is offered |
| `tls.library` | The OpenSSL version, and `Groups` or `Curves` in `/etc/ssl/openssl.cnf` | OpenSSL is 3.5 or later and nothing limits it to classical groups |
| `tls.nginx` | `ssl_ecdh_curve` in the nginx configuration, if nginx serves TLS | The hybrid group is not shut out |
| `vpn.wireguard` | `PresharedKey` for each peer in `/etc/wireguard/*.conf` | Every peer has one |
| `models.signatures` | Each model saved with `zernel model save` | Each has a signature, as `zernel model save` makes one where you have a key |
| `packages.signatures` | How packages are verified | Not yet: see below |
| `ssh.host-keys` | The host keys the SSH server uses | Not yet: see below |
| `ssh.user-keys` | `~/.ssh/*.pub` and `authorized_keys` of every account | Not yet: see below |
| `certificates` | Certificates under `/etc/ssl`, `/etc/nginx`, `/etc/apache2`, `/etc/letsencrypt/live`, `/usr/local/share/ca-certificates`, `/etc/zernel` | They use ML-DSA keys |

A finding only appears when there is something to look at. A machine without WireGuard has no WireGuard finding.

Each finding has one of five states:

- **PQC**: post-quantum algorithms only.
- **Hybrid PQC**: a post-quantum and a classical algorithm together.
- **Quantum-vulnerable**: RSA or elliptic curves alone. Fine today, breakable by a large quantum computer.
- **Weak today**: broken or too short already, such as DSA keys and RSA keys under 2048 bits.
- **Not determined**: it could not be read. The finding says why.

### What OpenSSH and the package archive cannot do yet

OpenSSH has hybrid post-quantum key exchange (`mlkem768x25519-sha256`, `sntrup761x25519-sha512`). It has no post-quantum host keys or user keys. Packages are verified with OpenPGP signatures, which are classical.

So three findings say "quantum-vulnerable" on every machine, name what they are waiting on, and have no fix. Zernel does not pretend otherwise. These are about proving identity when a connection is made, or about checking a package when it is installed. Traffic that was recorded earlier is not exposed by them: that depends on the key exchange, which can be fixed today.

### What the scan does not see

- Programs with their own TLS code: web browsers, and programs written in Go or Java. `tls.library` covers what uses the system's OpenSSL.
- What a server at the other end accepts. A hybrid key exchange needs both sides.
- Private keys. Only public keys and certificates are read.
- Anything behind a link in a home folder. The service reads as root, so in folders that belong to users it reads plain files only, and never follows a link to somebody else's.
- Model signatures are found, not checked. Checking means hashing the whole model: `zernel model verify <name>:<tag>` does that.
- Disk encryption, Kerberos tickets, application secrets, hardware tokens.

## The score

Each finding has a weight by what an attacker gains from breaking it:

| Weight | What depends on it | Why |
|---|---|---|
| 3 | Secrecy of data in transit | It can be recorded today and decrypted once a quantum computer exists |
| 2 | Integrity of something stored | Signed models, packages |
| 1 | Proof of identity | Only at risk from the day a quantum computer exists |

The score is the weight of the protected findings as a share of the weight of all findings, from 0 to 100. Findings that could not be determined are left out. Findings that nothing can be done about yet still count against the score: the machine is not ready there, and the report says how many points are waiting.

A freshly installed Zernel scores 25: only TLS is protected out of the box. With both SSH fixes applied it scores 75. The rest waits on OpenSSH and on the package archive.

## The fixes

`zernel pqc fixes` lists them with what each changes and what may stop working.

| Fix | What it writes | Undo |
|---|---|---|
| `ssh-server-pq-kex` | `/etc/ssh/sshd_config.d/00-zernel-pqc.conf` with one `KexAlgorithms` line | `sudo zernel pqc revert ssh-server-pq-kex` |
| `ssh-client-pq-kex` | `/etc/ssh/ssh_config.d/00-zernel-pqc.conf` with one `KexAlgorithms` line | `sudo zernel pqc revert ssh-client-pq-kex` |
| `sign-models` | A `.zernel-sig` file beside each unsigned model in `~/.zernel/models`, with the origin that was noted when the model was saved inside what is signed. A model whose files changed since it was saved is skipped | `zernel pqc sign-models --remove` |

The two SSH fixes limit key exchange to the hybrids the installed OpenSSH has. Each one:

1. Refuses if its file exists and Zernel did not write it.
2. Refuses if key exchange through Kerberos (`GSSAPIKeyExchange yes`) is switched on, which one line cannot make post-quantum.
3. Writes the file.
4. For the server, checks the configuration with `sshd -t`.
5. Reads the settings back with `sshd -T` or `ssh -G`, and checks that only hybrids are left.
6. For the server, reloads `ssh.service`. Sessions that are open stay open.

If any step fails, the file is taken out again and the fix reports the failure. Nothing else is touched: no existing file is edited.

Taking a fix out removes the file, checks the configuration and reloads the server. The file must still start with the line `# Written by zernel-pqcd`.

### Before applying the server fix on a machine you reach over SSH

Clients without hybrid key exchange can no longer log in: OpenSSH before 9.0, and older releases of other SSH programs. Your open session stays open. Before you close it, open a second one to make sure you can still get in. If you cannot, take the fix out from the session you still have.

`sign-models` is different: it works on your own files with your own key, so it runs as you and not through the service.

There is no fix for TLS because none is needed: OpenSSL 3.5 offers the hybrid group `X25519MLKEM768` first unless a configuration limits it. Where one does, the finding names the file and the line.

## Who may do what

| | Person at the machine | Remote login | root |
|---|---|---|---|
| Read the report, fixes and history | yes | administrator's password | yes |
| Apply or take out a fix | administrator's password, every time | administrator's password | yes |

These are the polkit actions `org.dyber.zernel.pqcd.read` and `org.dyber.zernel.pqcd.fix`. A site can change them with a polkit rule. Where polkit is not installed, only root is let in.

The live image is the exception: it has a rule of its own that lets its user through polkit without a password, for this as for everything else. An installed system asks.

The report is not open to every remote login because it names each account's keys.

Every fix applied or taken out, and every attempt that failed, is recorded with the time and the user who asked: `zernel pqc history`.

## The Readiness Center

`zernel-readiness-center`, "Quantum Readiness Center" in the launcher, is the desktop console of the service. It is laid out like a server management console:

- **Dashboard**: what to do next as numbered steps, the readiness score, the one thing that needs attention, and a tile for each area with the state of every finding in it.
- **All Findings**, and one page for each area: a table with a filter, and below it what was measured for the selected finding, what to do, and its fix.
- **Keys and Certificates**: every public key and certificate the scan found.
- **Changes**: every fix applied or taken out with who asked, and the score of each scan.

A fix is applied from a finding. The console first shows what the fix changes and what may stop working, then the service asks for an administrator's password. Taking a fix out works the same way.

The console holds no logic about cryptography: it draws what the service reports. Where the service is not running it scans directly with the user's own rights, says so at the top of every page, and offers no fix.

It is built with egui, the toolkit of QuantaWatch Desktop (Dyber's posture management product), so that QuantaWatch's pages can be brought into it. Network scanning, the CycloneDX inventory, the mapping to standards and the migration plan are not in it yet: each comes in once it shows only what was measured.

## For programs

The service is on the system bus and is started on first use.

| | |
|---|---|
| Name | `org.dyber.zernel.Pqcd` |
| Object | `/org/dyber/zernel/Pqcd` |
| Interface | `org.dyber.zernel.Pqcd1` |

| Method | Answer |
|---|---|
| `Scan()` | Scans now. The report |
| `Report()` | The newest report. Scans if there is none |
| `Fixes()` | The list of fixes, each with `applied` |
| `ApplyFix(id)` | What was done |
| `RevertFix(id)` | What was done |
| `History(limit)` | Past scores and changes, newest first |

Every answer is one string of JSON. The signal `Changed` says there is a new report. The types are in `zernel-pqcd/src/model.rs`, `fix.rs` and `store.rs`; fields are added, not changed, and the report has a `version`.

```bash
busctl call org.dyber.zernel.Pqcd /org/dyber/zernel/Pqcd org.dyber.zernel.Pqcd1 Report
```

`zernel-pqcd --scan` prints one report with the rights of whoever runs it and stores nothing.

## Files

| | |
|---|---|
| `/usr/bin/zernel-pqcd` | The service (package zernel-pqcd) |
| `/lib/systemd/system/zernel-pqcd.service` | Its unit. It runs as root with everything closed off except reading, and writing the two SSH folders above |
| `/usr/share/dbus-1/system-services/org.dyber.zernel.Pqcd.service` | Starts it on first use |
| `/usr/share/dbus-1/system.d/org.dyber.zernel.Pqcd.conf` | Who may own the name |
| `/usr/share/polkit-1/actions/org.dyber.zernel.pqcd.policy` | The two actions |
| `/var/lib/zernel-pqcd/pqcd.db` | Scans and the record of changes. The newest 500 scans are kept |
| `/usr/bin/zernel-readiness-center` | The Readiness Center (package zernel-readiness-center, desktop images) |
| `/usr/share/applications/org.dyber.zernel.readiness-center.desktop` | Its entry in the launcher |
