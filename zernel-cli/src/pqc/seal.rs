// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! Encrypting a file to a public key, and decrypting it.
//!
//! The file key comes from two key agreements with the recipient, used
//! together: ML-KEM (FIPS 203) and X25519. An attacker has to break both
//! to read the file. X25519 is there because ML-KEM and its
//! implementations are young; ML-KEM is there because a large quantum
//! computer would break X25519. TLS and SSH combine the two the same way.
//!
//! The algorithms are standard and OpenSSL does all of them. The way they
//! are put together below, and the file layout, are Zernel's own and have
//! not been reviewed by anyone outside Dyber.
//!
//! Layout of a `.zernel-enc` file:
//!
//! ```text
//! "ZRNLENC2"                       8 bytes
//! header length                    4 bytes, big endian
//! header                           JSON, see `Header`
//! chunks                           AES-256-GCM, 1 MiB of plaintext each,
//!                                  each followed by its 16-byte tag
//! ```
//!
//! Keys: `secret = ML-KEM shared secret || X25519 shared secret`, and
//! `file key = HKDF(secret, info = "zernel pqc file v2" || H)`, where `H`
//! is the SHA-256 of everything before the chunks. `H` is also the
//! additional data of every chunk, so the header cannot be changed.
//!
//! Chunks: the nonce is a random 7-byte prefix, a 4-byte chunk counter
//! and one byte that is 1 for the last chunk and 0 otherwise. Chunks can
//! therefore not be reordered, dropped or cut off at the end without the
//! decryption failing. A file is never held in memory as a whole.

use super::keys::{PrivateKeys, PublicKeys, LEVELS};
use super::ossl::{self, AEAD_NONCE_LEN, AEAD_TAG_LEN};
use anyhow::{anyhow, bail, Context, Result};
use base64::Engine;
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use zeroize::Zeroizing;

const B64: base64::engine::GeneralPurpose = base64::engine::general_purpose::STANDARD;

pub const MAGIC: &[u8; 8] = b"ZRNLENC2";
const CHUNK: usize = 1 << 20;
const MAX_HEADER: usize = 64 * 1024;
const NONCE_PREFIX: usize = 7;
const INFO: &[u8] = b"zernel pqc file v2";

#[derive(Serialize, Deserialize, Debug)]
pub struct Header {
    pub version: u32,
    /// "X25519+ML-KEM-768" or "X25519+ML-KEM-1024".
    pub kem: String,
    pub kdf: String,
    pub aead: String,
    pub chunk_size: u32,
    /// Id of the recipient's encryption keys (`PublicKeys::seal_id`).
    pub recipient: String,
    pub x25519_ephemeral: String,
    pub kem_ciphertext: String,
    pub nonce_prefix: String,
}

/// Removes a half-written output file unless told the work is complete.
struct Unfinished {
    path: PathBuf,
    done: bool,
}

impl Drop for Unfinished {
    fn drop(&mut self) {
        if !self.done {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

fn temporary(path: &Path) -> PathBuf {
    let mut name = path
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_default();
    name.push(".zernel-partial");
    path.with_file_name(name)
}

/// Fill `buffer` as far as the input allows. Less than a full buffer
/// means the input has ended.
fn read_full(input: &mut impl Read, buffer: &mut [u8]) -> std::io::Result<usize> {
    let mut filled = 0;
    while filled < buffer.len() {
        match input.read(&mut buffer[filled..])? {
            0 => break,
            n => filled += n,
        }
    }
    Ok(filled)
}

fn nonce(prefix: &[u8], counter: u32, last: bool) -> [u8; AEAD_NONCE_LEN] {
    let mut nonce = [0u8; AEAD_NONCE_LEN];
    nonce[..NONCE_PREFIX].copy_from_slice(prefix);
    nonce[NONCE_PREFIX..NONCE_PREFIX + 4].copy_from_slice(&counter.to_be_bytes());
    nonce[AEAD_NONCE_LEN - 1] = u8::from(last);
    nonce
}

fn file_key(
    hash: ossl::Hash,
    kem_secret: &[u8],
    x25519_secret: &[u8],
    bound: &[u8],
) -> Result<Zeroizing<Vec<u8>>> {
    let mut secret = Zeroizing::new(Vec::with_capacity(kem_secret.len() + x25519_secret.len()));
    secret.extend_from_slice(kem_secret);
    secret.extend_from_slice(x25519_secret);
    let mut info = INFO.to_vec();
    info.extend_from_slice(bound);
    ossl::hkdf(hash, &secret, b"", &info, ossl::AEAD_KEY_LEN)
}

/// Encrypt `input` to `recipient`, writing `output`. `input` is left as
/// it is.
pub fn encrypt(input: &Path, output: &Path, recipient: &PublicKeys) -> Result<u64> {
    let mut source = std::fs::File::open(input)
        .with_context(|| format!("could not read {}", input.display()))?;
    if !source.metadata()?.is_file() {
        bail!(
            "{} is not a file. To encrypt a folder, pack it first: tar -cf model.tar <folder>",
            input.display()
        );
    }
    let level = recipient.level;

    let ephemeral = ossl::x25519_generate()?;
    let x25519_secret = ossl::x25519_shared(&ephemeral, &recipient.x25519)?;
    let (kem_ciphertext, kem_secret) = ossl::encapsulate(&recipient.kem)?;
    let mut prefix = [0u8; NONCE_PREFIX];
    ossl::random(&mut prefix)?;

    let header = Header {
        version: 2,
        kem: level.kem_label(),
        kdf: level.kdf_label().into(),
        aead: "AES-256-GCM".into(),
        chunk_size: CHUNK as u32,
        recipient: recipient.seal_id()?,
        x25519_ephemeral: B64.encode(ossl::x25519_public_bytes(&ephemeral)?),
        kem_ciphertext: B64.encode(&kem_ciphertext),
        nonce_prefix: B64.encode(prefix),
    };
    let header_bytes = serde_json::to_vec(&header)?;
    let mut preamble = MAGIC.to_vec();
    preamble.extend_from_slice(&(header_bytes.len() as u32).to_be_bytes());
    preamble.extend_from_slice(&header_bytes);
    let bound = ossl::hash(ossl::Hash::Sha256, &preamble)?;
    let key = file_key(level.hash, &kem_secret, &x25519_secret, &bound)?;

    let partial = temporary(output);
    let mut guard = Unfinished {
        path: partial.clone(),
        done: false,
    };
    let mut sink = std::io::BufWriter::new(
        std::fs::File::create(&partial)
            .with_context(|| format!("could not write {}", partial.display()))?,
    );
    sink.write_all(&preamble)?;

    // Read one chunk ahead, to know which chunk is the last.
    let mut current = Zeroizing::new(vec![0u8; CHUNK]);
    let mut next = Zeroizing::new(vec![0u8; CHUNK]);
    let mut current_len = read_full(&mut source, &mut current)?;
    let mut counter = 0u32;
    let mut total = 0u64;
    loop {
        let next_len = if current_len == CHUNK {
            read_full(&mut source, &mut next)?
        } else {
            0
        };
        let last = next_len == 0;
        let sealed = ossl::aead_seal(
            &key,
            &nonce(&prefix, counter, last),
            &bound,
            &current[..current_len],
        )?;
        sink.write_all(&sealed)?;
        total += current_len as u64;
        if last {
            break;
        }
        std::mem::swap(&mut current, &mut next);
        current_len = next_len;
        counter = counter
            .checked_add(1)
            .ok_or_else(|| anyhow!("the file is too large"))?;
    }
    sink.flush()?;
    drop(sink);
    std::fs::rename(&partial, output)
        .with_context(|| format!("could not write {}", output.display()))?;
    guard.done = true;
    Ok(total)
}

/// Whether `path` is in the format this module writes. A file that is not
/// may be from zernel 0.1.0 (see `decrypt_legacy`).
pub fn is_current_format(path: &Path) -> Result<bool> {
    let mut file =
        std::fs::File::open(path).with_context(|| format!("could not read {}", path.display()))?;
    let mut magic = [0u8; 8];
    Ok(read_full(&mut file, &mut magic)? == magic.len() && &magic == MAGIC)
}

/// Read the header of an encrypted file: what it was encrypted with and
/// for whom.
pub fn read_header(path: &Path) -> Result<Header> {
    let mut file =
        std::fs::File::open(path).with_context(|| format!("could not read {}", path.display()))?;
    Ok(read_preamble(&mut file)?.0)
}

fn read_preamble(source: &mut impl Read) -> Result<(Header, Vec<u8>)> {
    let mut fixed = [0u8; 12];
    if read_full(source, &mut fixed)? != fixed.len() || &fixed[..8] != MAGIC {
        bail!("not a file encrypted by zernel pqc");
    }
    let length = u32::from_be_bytes([fixed[8], fixed[9], fixed[10], fixed[11]]) as usize;
    if length == 0 || length > MAX_HEADER {
        bail!("the encrypted file is damaged");
    }
    let mut header_bytes = vec![0u8; length];
    if read_full(source, &mut header_bytes)? != length {
        bail!("the encrypted file is cut off");
    }
    let header: Header = serde_json::from_slice(&header_bytes)
        .map_err(|_| anyhow!("the encrypted file is damaged"))?;
    let mut preamble = fixed.to_vec();
    preamble.extend_from_slice(&header_bytes);
    Ok((header, preamble))
}

const FAILED: &str = "decryption failed: this is not the right key, or the file was changed";

/// Decrypt `input` with `keys`, writing `output`. Nothing is left behind
/// if the file does not authenticate to its last byte.
pub fn decrypt(input: &Path, output: &Path, keys: &PrivateKeys) -> Result<u64> {
    let mut source = std::io::BufReader::new(
        std::fs::File::open(input)
            .with_context(|| format!("could not read {}", input.display()))?,
    );
    let (header, preamble) = read_preamble(&mut source)?;
    let level = LEVELS
        .into_iter()
        .find(|level| level.kem_label() == header.kem && level.kdf_label() == header.kdf)
        .ok_or_else(|| {
            anyhow!(
                "the file uses {}, which this version does not know",
                header.kem
            )
        })?;
    if header.version != 2 || header.aead != "AES-256-GCM" || header.chunk_size as usize != CHUNK {
        bail!("the file has a format this version does not know");
    }
    let mine = keys.public()?.seal_id()?;
    if header.recipient != mine || level != keys.level {
        bail!(
            "the file was encrypted for another key ({}), not this one ({})",
            super::keys::short(&header.recipient),
            super::keys::short(&mine)
        );
    }
    let damaged = || anyhow!("the encrypted file is damaged");
    let prefix = B64.decode(&header.nonce_prefix).map_err(|_| damaged())?;
    if prefix.len() != NONCE_PREFIX {
        return Err(damaged());
    }
    let ephemeral = ossl::x25519_public_from_bytes(
        &B64.decode(&header.x25519_ephemeral)
            .map_err(|_| damaged())?,
    )?;
    let kem_ciphertext = B64.decode(&header.kem_ciphertext).map_err(|_| damaged())?;
    let x25519_secret =
        ossl::x25519_shared(&keys.x25519, &ephemeral).map_err(|_| anyhow!(FAILED))?;
    let kem_secret = ossl::decapsulate(&keys.kem, &kem_ciphertext).map_err(|_| anyhow!(FAILED))?;
    let bound = ossl::hash(ossl::Hash::Sha256, &preamble)?;
    let key = file_key(level.hash, &kem_secret, &x25519_secret, &bound)?;

    let partial = temporary(output);
    let mut guard = Unfinished {
        path: partial.clone(),
        done: false,
    };
    let mut sink = std::io::BufWriter::new(
        std::fs::File::create(&partial)
            .with_context(|| format!("could not write {}", partial.display()))?,
    );
    let sealed_chunk = CHUNK + AEAD_TAG_LEN;
    let mut current = vec![0u8; sealed_chunk];
    let mut next = vec![0u8; sealed_chunk];
    let mut current_len = read_full(&mut source, &mut current)?;
    let mut counter = 0u32;
    let mut total = 0u64;
    loop {
        let next_len = if current_len == sealed_chunk {
            read_full(&mut source, &mut next)?
        } else {
            0
        };
        let last = next_len == 0;
        let plain = ossl::aead_open(
            &key,
            &nonce(&prefix, counter, last),
            &bound,
            &current[..current_len],
        )
        .map_err(|_| anyhow!(FAILED))?;
        sink.write_all(&plain)?;
        total += plain.len() as u64;
        if last {
            break;
        }
        std::mem::swap(&mut current, &mut next);
        current_len = next_len;
        counter = counter.checked_add(1).ok_or_else(|| anyhow!(FAILED))?;
    }
    sink.flush()?;
    drop(sink);
    std::fs::rename(&partial, output)
        .with_context(|| format!("could not write {}", output.display()))?;
    guard.done = true;
    Ok(total)
}

/// Decrypt a file written by zernel 0.1.0: a 12-byte nonce followed by
/// AES-256-GCM ciphertext under the 256-bit secret of a `.key.json` file.
/// That version encrypted in memory, so reading the file whole is no
/// worse than what made it.
pub fn decrypt_legacy(input: &Path, output: &Path, secret: &[u8]) -> Result<u64> {
    let data =
        std::fs::read(input).with_context(|| format!("could not read {}", input.display()))?;
    if data.len() < AEAD_NONCE_LEN + AEAD_TAG_LEN {
        bail!("{} is too short to be an encrypted file", input.display());
    }
    let (nonce, sealed) = data.split_at(AEAD_NONCE_LEN);
    let plain = ossl::aead_open(secret, nonce, b"", sealed).map_err(|_| anyhow!(FAILED))?;
    let partial = temporary(output);
    let mut guard = Unfinished {
        path: partial.clone(),
        done: false,
    };
    std::fs::write(&partial, &plain)
        .with_context(|| format!("could not write {}", partial.display()))?;
    std::fs::rename(&partial, output)
        .with_context(|| format!("could not write {}", output.display()))?;
    guard.done = true;
    Ok(plain.len() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pqc::keys::{LEVEL_3, LEVEL_5};

    fn pattern(length: usize) -> Vec<u8> {
        (0..length).map(|i| (i * 31 % 251) as u8).collect()
    }

    fn files(dir: &Path) -> (PathBuf, PathBuf, PathBuf) {
        (
            dir.join("model.bin"),
            dir.join("model.bin.zernel-enc"),
            dir.join("model.out"),
        )
    }

    #[test]
    fn nonces_differ_by_position_and_by_being_last() {
        let prefix = [1u8; NONCE_PREFIX];
        let all = [
            nonce(&prefix, 0, false),
            nonce(&prefix, 0, true),
            nonce(&prefix, 1, false),
            nonce(&[2u8; NONCE_PREFIX], 0, false),
        ];
        for (i, a) in all.iter().enumerate() {
            for b in &all[i + 1..] {
                assert_ne!(a, b);
            }
        }
        assert_eq!(
            nonce(&prefix, 258, true),
            [1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 2, 1]
        );
    }

    #[test]
    fn files_of_every_awkward_size_round_trip() {
        if !ossl::post_quantum_available() {
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let (plain_path, sealed_path, out_path) = files(tmp.path());
        let keys = PrivateKeys::generate(LEVEL_3).unwrap();
        let public = keys.public().unwrap();
        for length in [0, 1, CHUNK - 1, CHUNK, CHUNK + 1, 2 * CHUNK, 2 * CHUNK + 5] {
            let data = pattern(length);
            std::fs::write(&plain_path, &data).unwrap();
            assert_eq!(
                encrypt(&plain_path, &sealed_path, &public).unwrap(),
                length as u64
            );
            assert!(plain_path.exists(), "the original is left alone");
            assert!(is_current_format(&sealed_path).unwrap());
            let chunks = if length == 0 {
                1
            } else {
                length.div_ceil(CHUNK)
            };
            let preamble = std::fs::metadata(&sealed_path).unwrap().len() as usize
                - length
                - chunks * AEAD_TAG_LEN;
            assert!(preamble > 1500, "the header carries the ML-KEM ciphertext");

            assert_eq!(
                decrypt(&sealed_path, &out_path, &keys).unwrap(),
                length as u64
            );
            assert_eq!(std::fs::read(&out_path).unwrap(), data, "length {length}");
        }
    }

    #[test]
    fn level_5_round_trips_and_levels_do_not_mix() {
        if !ossl::post_quantum_available() {
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let (plain_path, sealed_path, out_path) = files(tmp.path());
        std::fs::write(&plain_path, b"weights").unwrap();
        let (three, five) = (
            PrivateKeys::generate(LEVEL_3).unwrap(),
            PrivateKeys::generate(LEVEL_5).unwrap(),
        );
        encrypt(&plain_path, &sealed_path, &five.public().unwrap()).unwrap();
        let header = read_header(&sealed_path).unwrap();
        assert_eq!(header.kem, "X25519+ML-KEM-1024");
        assert_eq!(header.kdf, "HKDF-SHA512");
        assert_eq!(header.recipient, five.public().unwrap().seal_id().unwrap());
        decrypt(&sealed_path, &out_path, &five).unwrap();
        assert_eq!(std::fs::read(&out_path).unwrap(), b"weights");
        let error = decrypt(&sealed_path, &out_path, &three)
            .unwrap_err()
            .to_string();
        assert!(error.contains("another key"), "{error}");
    }

    #[test]
    fn two_encryptions_of_one_file_share_nothing() {
        if !ossl::post_quantum_available() {
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let (plain_path, sealed_path, _) = files(tmp.path());
        std::fs::write(&plain_path, pattern(4096)).unwrap();
        let public = PrivateKeys::generate(LEVEL_3).unwrap().public().unwrap();
        encrypt(&plain_path, &sealed_path, &public).unwrap();
        let first = std::fs::read(&sealed_path).unwrap();
        encrypt(&plain_path, &sealed_path, &public).unwrap();
        let second = std::fs::read(&sealed_path).unwrap();
        assert_eq!(first.len(), second.len());
        assert_ne!(first[first.len() - 4096..], second[second.len() - 4096..]);
        let start = pattern(64);
        assert!(
            !first.windows(64).any(|w| w == start.as_slice()),
            "no plaintext in the output"
        );
    }

    #[test]
    fn every_kind_of_damage_is_caught_and_leaves_no_output() {
        if !ossl::post_quantum_available() {
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let (plain_path, sealed_path, out_path) = files(tmp.path());
        let keys = PrivateKeys::generate(LEVEL_3).unwrap();
        std::fs::write(&plain_path, pattern(2 * CHUNK + 100)).unwrap();
        encrypt(&plain_path, &sealed_path, &keys.public().unwrap()).unwrap();
        let good = std::fs::read(&sealed_path).unwrap();
        let header_len = u32::from_be_bytes(good[8..12].try_into().unwrap()) as usize;
        let body = 12 + header_len;
        let sealed_chunk = CHUNK + AEAD_TAG_LEN;

        let mut cases: Vec<(&str, Vec<u8>)> = Vec::new();
        let mut flipped = good.clone();
        flipped[body + 10] ^= 1;
        cases.push(("a bit in the first chunk", flipped));
        let mut flipped = good.clone();
        *flipped.last_mut().unwrap() ^= 1;
        cases.push(("the last tag", flipped));
        let mut flipped = good.clone();
        flipped[20] ^= 1;
        cases.push(("a byte of the header", flipped));
        cases.push((
            "the last chunk cut off",
            good[..body + 2 * sealed_chunk].to_vec(),
        ));
        cases.push((
            "the last two chunks cut off",
            good[..body + sealed_chunk].to_vec(),
        ));
        cases.push((
            "cut in the middle of a chunk",
            good[..body + sealed_chunk + 77].to_vec(),
        ));
        cases.push(("cut inside the header", good[..40].to_vec()));
        let mut swapped = good.clone();
        let (a, b) = (
            good[body..body + sealed_chunk].to_vec(),
            good[body + sealed_chunk..body + 2 * sealed_chunk].to_vec(),
        );
        swapped[body..body + sealed_chunk].copy_from_slice(&b);
        swapped[body + sealed_chunk..body + 2 * sealed_chunk].copy_from_slice(&a);
        cases.push(("two chunks swapped", swapped));
        let mut extended = good.clone();
        extended.extend_from_slice(&[0u8; 50]);
        cases.push(("bytes added at the end", extended));

        for (what, bytes) in cases {
            std::fs::write(&sealed_path, &bytes).unwrap();
            assert!(decrypt(&sealed_path, &out_path, &keys).is_err(), "{what}");
            assert!(!out_path.exists(), "{what}: no output");
            assert!(!temporary(&out_path).exists(), "{what}: no partial output");
        }

        // The right bytes with the wrong key.
        std::fs::write(&sealed_path, &good).unwrap();
        let stranger = PrivateKeys::generate(LEVEL_3).unwrap();
        assert!(decrypt(&sealed_path, &out_path, &stranger).is_err());
        assert!(!out_path.exists());
        decrypt(&sealed_path, &out_path, &keys).unwrap();
    }

    #[test]
    fn a_swapped_key_ciphertext_does_not_decrypt() {
        if !ossl::post_quantum_available() {
            return;
        }
        // Rebuild a file with another header that names the same
        // recipient. The chunks were made under the first header.
        let tmp = tempfile::tempdir().unwrap();
        let (plain_path, sealed_path, out_path) = files(tmp.path());
        let keys = PrivateKeys::generate(LEVEL_3).unwrap();
        std::fs::write(&plain_path, b"weights").unwrap();
        encrypt(&plain_path, &sealed_path, &keys.public().unwrap()).unwrap();
        let first = std::fs::read(&sealed_path).unwrap();
        encrypt(&plain_path, &sealed_path, &keys.public().unwrap()).unwrap();
        let second = std::fs::read(&sealed_path).unwrap();
        let body =
            |bytes: &[u8]| 12 + u32::from_be_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let mut mixed = second[..body(&second)].to_vec();
        mixed.extend_from_slice(&first[body(&first)..]);
        std::fs::write(&sealed_path, mixed).unwrap();
        assert!(decrypt(&sealed_path, &out_path, &keys).is_err());
    }

    #[test]
    fn a_folder_is_refused_with_advice() {
        if !ossl::post_quantum_available() {
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let public = PrivateKeys::generate(LEVEL_3).unwrap().public().unwrap();
        let error = encrypt(tmp.path(), &tmp.path().join("x.zernel-enc"), &public)
            .unwrap_err()
            .to_string();
        assert!(error.contains("tar"), "{error}");
    }

    #[test]
    fn files_from_0_1_0_still_decrypt() {
        // What zernel 0.1.0 wrote: nonce, then AES-256-GCM output.
        let tmp = tempfile::tempdir().unwrap();
        let (_, sealed_path, out_path) = files(tmp.path());
        let (secret, nonce) = ([5u8; 32], [6u8; 12]);
        let mut old = nonce.to_vec();
        old.extend_from_slice(&ossl::aead_seal(&secret, &nonce, b"", b"old weights").unwrap());
        std::fs::write(&sealed_path, &old).unwrap();
        assert!(!is_current_format(&sealed_path).unwrap());
        assert_eq!(
            decrypt_legacy(&sealed_path, &out_path, &secret).unwrap(),
            11
        );
        assert_eq!(std::fs::read(&out_path).unwrap(), b"old weights");
        std::fs::remove_file(&out_path).unwrap();
        assert!(decrypt_legacy(&sealed_path, &out_path, &[4u8; 32]).is_err());
        assert!(!out_path.exists());
    }
}
