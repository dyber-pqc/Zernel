# Post-quantum cryptography audit

Date: 2026-11-10. Audited at commit `b09e9a6` on branch `zernel-by-dyber`.
The crypto code, the website and the claims below are the same on `main`
(last changed 2026-04-03), so everything here applies to what is public.

Scope: every crate and script in the repository, and every place that
makes a claim about cryptography. Method: the source was read in full; the
release binary that the ISO build produces was run to confirm what the
source says; the base release (Debian 13) was checked for what it already
provides. Each finding names the line it comes from.

This is an engineering audit. It is not a certification or a legal
opinion.

## Summary

1. **There is no post-quantum cryptography in Zernel.** No ML-KEM, no
   ML-DSA, no other post-quantum algorithm, in any crate or dependency.
2. All cryptographic code is one file, `zernel-cli/src/commands/pqc.rs`.
   It uses SHA-256 and AES-256-GCM with random 32-byte keys.
3. What it calls a signature is a keyed hash made with a secret key. It
   proves nothing to a third party: whoever can check it can also forge
   it.
4. What it calls a key exchange does not exist. Files are encrypted with
   a key that sits in a file beside them.
5. `zernel pqc verify` exits with success when a file has been tampered
   with.
6. `zernel pqc boot-verify` verifies nothing, and Zernel does not support
   Secure Boot at all.
7. `zernel audit report` prints fixed text that lists controls Zernel
   does not have.
8. More than 50 public statements in the README, the docs, the website
   and the command output are false or misleading. Section 3 lists them.

The base release already ships real, standard implementations: OpenSSL
3.5.7 has ML-KEM, ML-DSA and SLH-DSA built in (section 4). The
recommendation in section 5 is to use it.

## 1. What the code does

Dependencies of `zernel-cli` that do cryptography
(`zernel-cli/Cargo.toml:33-36`): `sha2`, `aes-gcm`, `rand`, `base64`.
`Cargo.lock` has no `ml-kem`, `ml-dsa`, `oqs` or `pqcrypto` crate. No other
crate in the workspace and no Python or shell code does any cryptography.

| Command | What it says | What it does | Source |
|---|---|---|---|
| `pqc keygen` | "Generate a new PQC keypair (ML-KEM + ML-DSA compatible)" | Writes two unrelated random 32-byte values to `~/.zernel/pqc/NAME.key.json`. `secret_key` is used as both the AES key and the keyed-hash key. `public_key` is only hashed to make the key id. Nothing else ever reads it. | `pqc.rs:30`, `117-123`, `231-245` |
| `pqc sign` | "Sign a model, checkpoint, or file" | Computes SHA-256 of the file, then SHA-256 of `secret_key` followed by that hash in hex, and writes both to `PATH.zernel-sig`. | `pqc.rs:169-174`, `280-293` |
| `pqc verify` | "Verify a signature" | Looks for a key file with the same key id, reads its **secret** key, and recomputes the same hash. | `pqc.rs:315-346` |
| `pqc encrypt` | "Encrypt a file or directory with PQC key exchange" | AES-256-GCM over the whole file with the stored `secret_key` and a random 96-bit nonce. Writes nonce then ciphertext to `PATH.zernel-enc`, deletes the original. No key encapsulation of any kind. Fails on a directory. | `pqc.rs:49`, `354-402` |
| `pqc decrypt` | "Decrypt a file" | The reverse. | `pqc.rs:404-431` |
| `pqc status`, `pqc keys` | "Algorithm: ML-DSA-65 (signing) + ML-KEM-768 (encryption)" | Print that text and list key files. | `pqc.rs:188`, `499-524` |
| `pqc boot-verify` | "Verify secure boot chain" | Prints whether `/sys/firmware/efi` exists, the value of the SecureBoot variable, whether `/boot` exists and whether a sched_ext scheduler is loaded. Then prints a "PQC Secure Boot chain" line and three instructions. It checks no signature. | `pqc.rs:433-497` |
| `audit trail` | "PQC signed: YES" | Prints YES if a file named `output.log.zernel-sig` exists. It does not check it. | `audit.rs:74-83` |
| `audit report` | "SOC 2 Type II Compliance Report", "HIPAA Compliance Controls" | Prints fixed text. It examines nothing on the machine. | `audit.rs:240-284` |
| `audit provenance` | "Provenance chain" | Prints five fixed lines. | `audit.rs:226-238` |
| `secure scan` | "OK: PQC keys configured" | Prints OK if `~/.zernel/pqc` contains any file. | `secure.rs:162-174` |

The labels are written into the files too. Every key file and every
signature file carries
`"algorithm": "ML-DSA-65+ML-KEM-768 (SHA256-HMAC+AES256-GCM hybrid)"`
(`pqc.rs:240`, `285`).

### Confirmed by running the binary

Run with `target/release/zernel` as built by the ISO build, in a clean
home directory.

- **The signature is a plain keyed hash.** This reproduces the
  `signature` field of a `.zernel-sig` file exactly, using only the
  `secret_key` from the key file:

  ```bash
  { printf %s "$SECRET_KEY_BASE64" | base64 -d; sha256sum model.bin | cut -d' ' -f1 | tr -d '\n'; } | sha256sum
  ```

- **The public key is not used.** Overwriting `public_key` in the key
  file with zeros changes nothing: `verify` still prints "VERIFIED".
- **Verification needs the secret key.** Without the key file `verify`
  prints "Key not found" and "Import the signing key". There is no way
  to check a signature without also being able to make one.
- **`verify` exits 0 in every case**: valid, tampered, key missing, no
  signature at all (`pqc.rs:302-306`, `328-333`, `348-351`). A script
  cannot tell the difference.
- **The same directory gives three different hashes** when signed as
  `d`, `./d` and `/tmp/w/d`, because the path as typed goes into the
  hash (`pqc.rs:139`). A signature made with one spelling fails with
  another.
- **Encrypting a directory fails** with "Is a directory", though the
  help says "file or directory" (`pqc.rs:367`).
- `encrypt` prints "Algorithm: AES-256-GCM (key from ML-KEM-768
  exchange)" (`pqc.rs:396`). No exchange takes place.

## 2. Other defects in the same code

These matter for the rewrite. None of them is the main problem.

| Defect | Source |
|---|---|
| One key is used for two purposes, the keyed hash and AES-GCM. | `pqc.rs:281`, `375` |
| The keyed hash is SHA-256 of key then message, not HMAC, although the comments and `docs/cli.md` call it HMAC. That construction allows length extension in general. Here the message has a fixed length, which limits the damage. | `pqc.rs:168-174` |
| Tags are compared with `==`, which is not constant time. | `pqc.rs:179` |
| Only the file hash is covered by the tag. The key id, the algorithm label and the time in the signature file can be edited freely. | `pqc.rs:283-290` |
| Directory hashing joins path and content with no lengths, so different trees can hash alike. Any file with `.zernel-sig` anywhere in its path is skipped. | `pqc.rs:137-141`, `152` |
| Whole files are read into memory, for hashing and for encryption. Model checkpoints are tens of gigabytes. | `pqc.rs:130`, `138`, `367` |
| The encrypted file has no header: no format version, no key id, no algorithm. A later format cannot be told apart from it. | `pqc.rs:383-388` |
| The plaintext is removed with an ordinary delete after encryption. | `pqc.rs:391` |
| A key file with a short key, or a signature file with a short key id, makes the program panic. | `pqc.rs:201`, `278`, `313`, `349`, `375`, `417`, `511` |
| The key file is created with default permissions and restricted afterwards. The secret is stored unencrypted. | `pqc.rs:248-255` |
| The key name goes into a file path unchecked, so `--name ../../x` writes outside the key store. | `pqc.rs:105-107` |
| The unit tests only check that the keyed hash and AES-GCM round-trip. No test could notice that the algorithms are not the ones named. | `pqc.rs:529-570` |

## 3. Public claims

Verdicts: **False** (the thing does not exist), **Misleading** (something
exists, but not what a reader would understand), **True**.

### README.md

| Line | Claim | Verdict |
|---|---|---|
| 112 | Model security: "PQC encrypted", "Quantum-resistant AES-256-GCM + ML-KEM key exchange" | False. No ML-KEM, no key exchange. |
| 114 | Compliance: "One command", "generates compliance reports" | Misleading. The command prints fixed text. |
| 159-161 | Heading "Quantum-Resistant Model Security"; "protects them with post-quantum cryptography" | False |
| 164 | `keygen`: "Generate ML-KEM + ML-DSA keypair" | False |
| 165 | `sign`: "Sign model (tamper detection)" | Misleading. It detects accidental change. Anyone with the key file can re-sign, and nobody without it can check. |
| 166 | `encrypt`: "AES-256-GCM encryption at rest" | True, for single files, with the key stored in plain form in the same home directory. |
| 167 | `verify`: "Verify no tampering" | Misleading. See above, and the exit status is always success. |
| 168 | `boot-verify`: "Verify secure boot chain" | False |
| 171 | "Zernel's PQC protects your IP against this threat today" | False |
| 268 | Audit record includes "PQC sig" | Misleading. Presence of a file, unchecked. |
| 269, 272, 273 | "SOC 2 / HIPAA compliance export", "Generate SOC 2 Type II compliance report", "Generate HIPAA compliance controls" | Misleading. The export is a dump of the experiments table. The reports are fixed text. |
| 361 | Architecture diagram lists "PQC" | False |
| 372-373 | "PQC Secure Boot", "Quantum-resistant boot chain" | False. `docs/installation.md:157` and `:256` say Secure Boot is not supported. |
| 448 | "PQC encryption + quantum-resistant signatures" | False |
| 463 | "PQC Crypto: sha2, aes-gcm (ML-KEM/ML-DSA compatible)" | False. "Compatible" has no meaning here. |
| 486 | "[x] Phase 5: PQC security (ML-KEM, ML-DSA, AES-256-GCM)" | False for the first two |
| 498 | "Quantum-secure models" | False |

### docs/cli.md

| Line | Claim | Verdict |
|---|---|---|
| 388-390 | "Quantum-resistant cryptographic tools" | False |
| 394 | "Generate ML-KEM + ML-DSA compatible keypair" | False |
| 395 | "Sign a model/checkpoint (SHA-256 + HMAC)" | Misleading. The primitive is nearly right (it is not HMAC). It is not a signature. |
| 397 | "Encrypt with AES-256-GCM (PQC key exchange)" | False for the second half |
| 399 | "Verify UEFI Secure Boot chain" | False |
| 405 | "Cryptographic signatures prove who trained a model, when, on what data" | False. A shared-key tag cannot prove who made it, and the time is not covered. |
| 406 | "If a checkpoint is modified, signature verification fails immediately" | Misleading. It prints a message and exits with success. |
| 407 | "PQC is required by NIST for all new federal systems by 2035" | Misleading. 2035 is the United States government's target year for completing the migration, and the year after which NIST plans to disallow RSA and elliptic-curve algorithms. Neither is a rule about new systems. |
| 410 | "Signing: ML-DSA-65 compatible (FIPS 204)" | False |
| 411 | "Encryption: ML-KEM-768 compatible (FIPS 203)", "with PQC key encapsulation" | False |
| 412 | "Hashing: SHA-256 for file integrity" | True |
| 458-474 | "Immutable training logs", SOC 2 and HIPAA "Compliance Standards Supported" | Misleading. The log is an ordinary SQLite file. The reports are fixed text. |

### docs/technical-reference.md

The same statements as the README: lines 26, 71-83, 228, 239-240, 297,
312, 334, 344. Same verdicts.

### Website

| Where | Claim | Verdict |
|---|---|---|
| `website/index.html:86` | "Quantum-secure models" | False |
| `website/index.html:160-162` | "Quantum-resistant encryption and signatures for model weights. AES-256-GCM + ML-KEM compatible." | False |
| `website/index.html:176-177` | "SOC 2 and HIPAA compliance reports. Immutable audit trail" | Misleading |
| `website/index.html:203` | "PQC encryption + quantum-resistant signatures" | False |
| `website/demo.html:115-122` | Scripted terminal demo: "Algorithm: ML-DSA-65 + ML-KEM-768 (hybrid)", "Model weights are now quantum-resistant signed" | False |
| `website/blog-how-we-built-zernel.html:91` | "post-quantum cryptographic protection for model weights" | False |

### Text the program prints or stores

| Where | Text | Verdict |
|---|---|---|
| `main.rs:130` | Command group "Post-Quantum Cryptography" | False |
| `pqc.rs:3-12`, `30`, `49` | Module description and command help | False |
| `pqc.rs:188`, `258` | "ML-DSA-65 (signing) + ML-KEM-768 (encryption)", "(hybrid)" | False |
| `pqc.rs:240` | Algorithm label stored in every key and signature file | False |
| `pqc.rs:396` | "key from ML-KEM-768 exchange" | False |
| `pqc.rs:482-490` | "PQC-signed GRUB", "PQC-signed Kernel", "Enroll PQC key in UEFI firmware" | False. No boot loader or firmware checks these files. |
| `audit.rs:250` | "PQC keypair authentication for model access" | False. No such feature. |
| `audit.rs:254` | "AES-256-GCM encryption for model weights at rest" | Misleading. Only for files a user chose to encrypt. The report does not look. |
| `audit.rs:255`, `275` | "ML-KEM-768 compatible key exchange", "PQC-compatible key exchange for data in transit" | False. Zernel encrypts nothing in transit. |
| `audit.rs:263`, `278` | "Immutable experiment audit trail in SQLite", "Immutable experiment logs" | False. Nothing makes them immutable. |
| `audit.rs:264`, `270` | "PQC signatures for model provenance", "PQC encrypted model storage" | False |
| `secure.rs:164-171` | "Post-Quantum Cryptography", "OK: PQC keys configured" | False |

Not in this repository, but in the design mockups: SSH host keys with
ML-DSA. Upstream OpenSSH has no such key type (section 4).

## 4. What the base release already provides

Checked in a Debian 13 container with the packages Zernel ships.

- **OpenSSL 3.5.7** (`openssl 3.5.7-1~deb13u3`). Built in, in the default
  provider: ML-KEM-512, -768 and -1024; the hybrid groups X25519MLKEM768,
  SecP256r1MLKEM768, SecP384r1MLKEM1024 and X448MLKEM1024; ML-DSA-44, -65
  and -87; twelve SLH-DSA parameter sets.
- A real ML-DSA-65 signature works from the command line: the signature
  is 3309 bytes, it verifies with the public key alone, and it fails
  after the file changes. A real ML-KEM-768 encapsulation works: a 1088
  byte ciphertext and a 32 byte shared secret that both sides agree on.
- **OpenSSH 10.0p2.** The hybrid key exchange `mlkem768x25519-sha256` is
  there. There are no ML-DSA host key types: `ssh -Q key` lists none.
- **liboqs and oqs-provider are not packaged** in Debian 13.

## 5. Options for real ML-KEM and ML-DSA

| | A. RustCrypto crates | B. OpenSSL 3.5 | C. liboqs, oqs-provider | D. QUAC 100 |
|---|---|---|---|---|
| What | `ml-kem` 0.3.4 and `ml-dsa` 0.1.2, pure Rust, both updated 2026-10-31 | The system library, 3.5.7, a long-term support release | Open Quantum Safe's C library; Rust crate `oqs` 0.11.0 (2025-05-01) | Dyber's accelerator card |
| Review status | Both READMEs state the code has never been independently audited | Widely deployed and reviewed; the same code that TLS and SSH on the machine use | Its README advises against production use and against protecting sensitive data | Not known here |
| Who patches it | Us, by bumping the crate and rebuilding | The base release's security updates, without rebuilding Zernel | Us. It is not packaged, so it would be built from source into the binary | Dyber |
| Fit with the CLI | Easy. Rust 1.87 or later, which the builder has. The binary stays self-contained | The `openssl` crate must go from 0.10.76 to 0.10.82, which has ML-DSA signing and the key types. Encapsulation is only in the raw bindings (`openssl-sys` 0.9.118), so it needs a small wrapper of our own with `unsafe` code. The binary gains a dependency on libssl 3.5 or later; today it links no TLS library at run time | Heavy: CMake and a C toolchain in every build | Nothing to build against: the repository has no driver, SDK or interface for it |
| Key and signature formats | Standard encodings through its `pkcs8` feature. Interoperation with OpenSSL is untested | Standard PEM files. Anyone can verify a Zernel signature with the plain `openssl` command | Its own, or OpenSSL's through the provider | Not known |
| Outside Zernel | Works on any Linux | Needs OpenSSL 3.5 or later. Older distributions, such as Ubuntu 24.04 with 3.0, could not run `zernel pqc` | Works anywhere, at the cost above | Needs the card |
| Unneeded because | | | OpenSSL 3.5 has these algorithms itself | |

### Recommendation

**Use OpenSSL 3.5 (option B), behind a small internal interface so a
QUAC 100 backend can be added in Phase 4.**

- It is the one implementation here that others have reviewed and that
  someone else keeps patched.
- Its keys and signatures are standard files. A customer can check a
  model signature with `openssl pkeyutl -verify` and no Zernel software,
  which is what makes a signature worth having.
- The Readiness Center will inspect and reconfigure sshd and TLS
  services, which use this same library. One stack to reason about.
- The cost is real: the standalone `zernel` binary would need OpenSSL 3.5
  on the host. On Zernel itself that is always true. For other
  distributions the command should say plainly that it needs OpenSSL 3.5.

Option A is the fallback if a self-contained binary matters more than
review status. It should not be presented as audited cryptography.
Option C adds work and risk for nothing OpenSSL lacks. Option D cannot be
judged until its interface exists.

### Decisions needed before implementing

1. **Library**: B (recommended) or A.
2. **Strength**: ML-KEM-768 with ML-DSA-65 is what the docs and mockups
   name. CNSA 2.0, which the mockups also show, requires ML-KEM-1024 and
   ML-DSA-87. Recommended: 768 and 65 by default, with an option for
   1024 and 87, and the words "CNSA 2.0" only when that option is in use.
3. **Hybrid or not**: recommended for encryption, X25519 together with
   ML-KEM, so a flaw in either one alone does not expose the file. For
   signatures, ML-DSA alone, with an optional Ed25519 signature beside it.
4. **Existing files**: section 6.
5. **`boot-verify` and `audit report`**: remove them, or rewrite them to
   report only what they measure.

### Shape of the replacement

About the size of the current file again, plus tests.

- Keys as standard PEM files: a private key readable only by its owner,
  optionally protected by a passphrase, and a public key that can be
  handed out.
- Signing: a manifest of the files (relative paths, sizes, SHA-256 or
  SHA-512 hashes) signed with ML-DSA using a fixed context string.
  Verification needs only the public key and exits non-zero on any
  failure.
- Encryption: encapsulate to the recipient's public key, derive the file
  key with HKDF, encrypt in chunks with AES-256-GCM so a large checkpoint
  never has to fit in memory. A header carries a format version, the
  algorithms and the key id.
- Tests against NIST's published known-answer vectors, and both ways
  against the `openssl` command.

## 6. What a fix would break

- **Key files** (`~/.zernel/pqc/*.key.json`, version "1.0"): symmetric
  keys. They cannot become ML-DSA or ML-KEM keys. New keys are needed.
- **Signature files** (`*.zernel-sig`): they were never signatures.
  They cannot be upgraded. Everything must be signed again. The new
  `verify` should recognise an old file and say what it is.
- **Encrypted files** (`*.zernel-enc`): these hold real data and have no
  header. The new tool must keep a way to decrypt them with the old key
  file, or users lose their files.

Zernel is at 0.1.0, so few such files should exist. The README has been
public since at least April, so some may.

## 7. What must not be claimed, even after the fix

- **ML-DSA SSH host keys.** Upstream OpenSSH has none. Hybrid ML-KEM key
  exchange is the true statement.
- **A quantum-resistant or PQC boot chain.** Zernel does not support
  Secure Boot. Deployed UEFI firmware verifies RSA signatures, and the
  6.12 kernel in the base release verifies modules with RSA or ECDSA.
- **"FIPS validated" or "FIPS compliant".** "Implements ML-KEM (FIPS
  203) and ML-DSA (FIPS 204)" is accurate. Validation is a certificate
  issued for a specific module, and Zernel holds none.
- **"CNSA 2.0 compliant"**, unless ML-KEM-1024 and ML-DSA-87 are in use.
- **"SOC 2 report", "HIPAA compliant".** Software cannot issue either.
  It can list the evidence it collected.
- **"Quantum-secure", "quantum-proof".** No algorithm is proven secure.
  "Quantum-resistant" for ML-KEM and ML-DSA is the accepted wording.
- **AES-256-GCM as post-quantum cryptography.** AES-256 is considered
  adequate against known quantum attacks. It is not what the term means.
- **A standard or reviewed file format.** The algorithms are standard.
  How an encrypted file is laid out, and how ML-KEM and X25519 are
  combined for it, would be Zernel's own design until someone outside
  reviews it.

## 8. Claims to correct now

These are public today. The wording below is true of the current code
and can go out before any fix.

| Where | Replace with |
|---|---|
| `README.md:112` | Model security: "Encrypted at rest", "AES-256-GCM file encryption. Post-quantum key exchange is planned." |
| `README.md:159-171` | Heading "Model integrity and encryption". Text: "Zernel can encrypt model files with AES-256-GCM and record a SHA-256 integrity tag for them. Post-quantum signatures (ML-DSA) and key exchange (ML-KEM) are in development and are not in this release." Drop the `keygen` and `boot-verify` comments and the last paragraph. |
| `README.md:361`, `372-373` | Remove "PQC", "PQC Secure Boot" and "Quantum-resistant boot chain". |
| `README.md:448` | "AES-256-GCM encryption for model files" |
| `README.md:463` | "File encryption: sha2, aes-gcm" |
| `README.md:486` | "[ ] Phase 5: Post-quantum security (ML-KEM, ML-DSA)", unchecked |
| `README.md:498`, `website/index.html:86` | Remove "Quantum-secure models." |
| `README.md:114`, `269-273`, `docs/cli.md:458-474`, `website/index.html:176-177` | "`zernel audit export` exports the experiment history as JSON or CSV." Remove the SOC 2 and HIPAA statements. |
| `docs/cli.md:388-412` | Title "File integrity and encryption (`zernel pqc`)". Describe the commands as they are: an integrity tag made with a secret key, AES-256-GCM with a stored key. Remove "Why PQC for ML?" and the standards list. |
| `docs/technical-reference.md` | The same edits as the README. |
| `website/index.html:160-162`, `203` | "File encryption for model weights with AES-256-GCM. Post-quantum signatures and key exchange are in development." |
| `website/demo.html:115-122` | Remove the `pqc keygen` and `pqc sign` steps. |
| `website/blog-how-we-built-zernel.html:91` | "encryption at rest for model weights" |
| `pqc.rs:188`, `240`, `258`, `396` | "Integrity: SHA-256 keyed tag. Encryption: AES-256-GCM. No post-quantum algorithms yet." New key and signature files get the label "SHA256-keyed-tag+AES256-GCM". |
| `pqc.rs:433-497` | Print the measured facts only. Remove the chain line and the three instructions. |
| `pqc.rs` `verify` | Exit non-zero when the file was changed, the tag is wrong, the key is missing or there is no tag. |
| `audit.rs:240-284` | Remove the fixed reports, or print "not implemented". |
| `audit.rs:80`, `secure.rs:164-171` | "Integrity tag: present (not checked)"; "Keys: present". |

## 9. After the audit

Dyber chose OpenSSL 3.5 (option B). The change that follows this
document in the history does the following. Sections 1 to 3 describe the
code before it.

- `zernel pqc` is rewritten on OpenSSL (`zernel-cli/src/pqc/`). Signatures
  are ML-DSA. Encryption is ML-KEM together with X25519, then AES-256-GCM
  in chunks. Level 3 uses ML-DSA-65 and ML-KEM-768, level 5 uses ML-DSA-87
  and ML-KEM-1024.
- Keys are standard PEM files. A signature can be checked with the plain
  `openssl` command; `docs/cli.md` shows how, and a test does it.
- `verify` fails, with a non-zero exit status, unless everything is as
  signed by a key the caller trusts.
- `.zernel-enc` files from 0.1.0 still decrypt with their old key file.
  `.zernel-sig` files from 0.1.0 are reported as keyed checksums.
- `boot-verify` is now `boot-status`. It reports the firmware and Secure
  Boot state and says that it verifies nothing.
- `zernel audit report` lists the evidence Zernel can give an auditor
  instead of printing a report. `audit trail` checks the signature it
  mentions.
- The README, the docs and the website say what the code does.

The program builds against any OpenSSL 3 and finds out when it runs
whether ML-DSA and ML-KEM are there. On a system with an older OpenSSL it
says so and refuses. Checked on Ubuntu 24.04, which has 3.0: the program
builds and its tests pass there, and a binary built against 3.5 runs
there too.

One cost, as section 5 said: the `zernel` program used to need no TLS
library at run time and now needs OpenSSL 3 (`libssl.so.3`) to start at
all. Building it now needs Rust 1.80 or later, because the OpenSSL
bindings do.

Taken from the recommendations in section 5, and open to change: the two
levels, X25519 beside ML-KEM, ML-DSA alone for signatures, `boot-verify`
and `audit report` rewritten rather than removed, and originals kept
after encryption unless `--remove` is given.

Not done:

- a second, classical signature beside ML-DSA
- a passphrase on the private key file
- encrypting a folder (pack it with `tar` first)
- a QUAC 100 backend
- an outside review of the encrypted file format
