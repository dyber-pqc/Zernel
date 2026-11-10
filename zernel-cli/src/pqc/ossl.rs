// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! Every call into OpenSSL that `zernel pqc` makes.
//!
//! All cryptography here is done by the OpenSSL library the system ships:
//! ML-DSA (FIPS 204), ML-KEM (FIPS 203), X25519, HKDF, AES-256-GCM and
//! SHA-2. Nothing is implemented in this crate. The rest of the `pqc`
//! module only arranges inputs and outputs.
//!
//! ML-DSA and ML-KEM need OpenSSL 3.5 or later. This file is written
//! against the interfaces OpenSSL has had since 3.0 and asks for the
//! algorithms by name, so the program builds on older systems and finds
//! out when it runs whether the library has them (see [`supports`]).
//!
//! A hardware backend such as QUAC 100 would stand in for the functions
//! of this file: generate, sign, verify, encapsulate, decapsulate.

use anyhow::{anyhow, bail, Result};
use foreign_types::{ForeignType, ForeignTypeRef};
use openssl::derive::Deriver;
use openssl::error::ErrorStack;
use openssl::hash::{Hasher, MessageDigest};
use openssl::md::{Md, MdRef};
use openssl::md_ctx::MdCtx;
use openssl::pkey::{HasPublic, Id, KeyType, PKey, PKeyRef, Private, Public};
use openssl::pkey_ctx::PkeyCtx;
use openssl::symm::{Cipher, Crypter, Mode};
use openssl_sys as ffi;
use std::ffi::CString;
use std::ptr;
use zeroize::Zeroizing;

pub const AEAD_KEY_LEN: usize = 32;
pub const AEAD_NONCE_LEN: usize = 12;
pub const AEAD_TAG_LEN: usize = 16;

/// The hash a security level uses for file digests and key derivation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hash {
    Sha256,
    Sha512,
}

impl Hash {
    pub fn name(self) -> &'static str {
        match self {
            Hash::Sha256 => "sha256",
            Hash::Sha512 => "sha512",
        }
    }

    pub fn from_name(name: &str) -> Option<Hash> {
        match name {
            "sha256" => Some(Hash::Sha256),
            "sha512" => Some(Hash::Sha512),
            _ => None,
        }
    }

    fn digest(self) -> MessageDigest {
        match self {
            Hash::Sha256 => MessageDigest::sha256(),
            Hash::Sha512 => MessageDigest::sha512(),
        }
    }

    fn md(self) -> &'static MdRef {
        match self {
            Hash::Sha256 => Md::sha256(),
            Hash::Sha512 => Md::sha512(),
        }
    }
}

/// The OpenSSL library this program is running with.
pub fn library_version() -> &'static str {
    openssl::version::version()
}

/// What to tell the user when the library lacks an algorithm.
pub fn unsupported(algorithm: &str) -> anyhow::Error {
    // Leave nothing on OpenSSL's error queue for a later call to trip over.
    let _ = ErrorStack::get();
    anyhow!(
        "{algorithm} is not available: it needs OpenSSL 3.5 or later, and this system has {}",
        library_version()
    )
}

fn key_type(algorithm: &str) -> Option<KeyType> {
    match algorithm {
        "ML-DSA-65" => Some(KeyType::ML_DSA_65),
        "ML-DSA-87" => Some(KeyType::ML_DSA_87),
        "ML-KEM-768" => Some(KeyType::ML_KEM_768),
        "ML-KEM-1024" => Some(KeyType::ML_KEM_1024),
        "X25519" => Some(KeyType::X25519),
        _ => None,
    }
}

/// Whether `key` is a key of the named algorithm.
pub fn is_algorithm<T>(key: &PKeyRef<T>, algorithm: &str) -> bool {
    key_type(algorithm).is_some_and(|t| key.is_a(t))
}

/// Frees an `EVP_PKEY_CTX` when it goes out of scope.
struct Ctx(*mut ffi::EVP_PKEY_CTX);

impl Drop for Ctx {
    fn drop(&mut self) {
        // SAFETY: the pointer came from EVP_PKEY_CTX_new* and is freed once.
        unsafe { ffi::EVP_PKEY_CTX_free(self.0) }
    }
}

/// A context for making keys of `algorithm`, or None if the library does
/// not know it.
fn keygen_context(algorithm: &str) -> Option<Ctx> {
    let name = CString::new(algorithm).ok()?;
    openssl::init();
    // SAFETY: `name` is a valid C string for the duration of the call. A
    // null library context and a null property query select the defaults.
    let raw =
        unsafe { ffi::EVP_PKEY_CTX_new_from_name(ptr::null_mut(), name.as_ptr(), ptr::null()) };
    if raw.is_null() {
        let _ = ErrorStack::get();
        return None;
    }
    let ctx = Ctx(raw);
    // SAFETY: `ctx.0` is a live context.
    if unsafe { ffi::EVP_PKEY_keygen_init(ctx.0) } != 1 {
        let _ = ErrorStack::get();
        return None;
    }
    Some(ctx)
}

/// Whether the running OpenSSL can make keys for `algorithm`.
pub fn supports(algorithm: &str) -> bool {
    keygen_context(algorithm).is_some()
}

/// Generate a key pair for `algorithm`, for example "ML-DSA-65".
pub fn generate(algorithm: &str) -> Result<PKey<Private>> {
    let ctx = keygen_context(algorithm).ok_or_else(|| unsupported(algorithm))?;
    let mut key: *mut ffi::EVP_PKEY = ptr::null_mut();
    // SAFETY: `ctx.0` is a live context initialised for key generation and
    // `key` is a valid place for the result.
    let ok = unsafe { ffi::EVP_PKEY_keygen(ctx.0, &mut key) } == 1;
    if !ok || key.is_null() {
        bail!(
            "could not generate a {algorithm} key: {}",
            ErrorStack::get()
        );
    }
    // SAFETY: `key` is a new EVP_PKEY that nothing else owns.
    Ok(unsafe { PKey::from_ptr(key) })
}

/// Sign `message`. For ML-DSA this is the plain algorithm of FIPS 204 with
/// an empty context string, which is also what `openssl pkeyutl -sign`
/// does, so either tool can check the other's signatures.
pub fn sign(key: &PKeyRef<Private>, message: &[u8]) -> Result<Vec<u8>> {
    let mut ctx = MdCtx::new()?;
    ctx.digest_sign_init::<Private>(None, key)?;
    let mut signature = Vec::new();
    ctx.digest_sign_to_vec(message, &mut signature)?;
    Ok(signature)
}

/// Whether `signature` is `key`'s signature of `message`. A malformed
/// signature is simply not valid.
pub fn verify<T: HasPublic>(key: &PKeyRef<T>, message: &[u8], signature: &[u8]) -> Result<bool> {
    let mut ctx = MdCtx::new()?;
    ctx.digest_verify_init(None, key)?;
    let valid = ctx.digest_verify(message, signature).unwrap_or(false);
    let _ = ErrorStack::get();
    Ok(valid)
}

/// ML-KEM encapsulation against a public key: the ciphertext to send and
/// the shared secret.
pub fn encapsulate<T: HasPublic>(key: &PKeyRef<T>) -> Result<(Vec<u8>, Zeroizing<Vec<u8>>)> {
    // SAFETY: `key` is a live key. A null engine selects the default.
    let raw = unsafe { ffi::EVP_PKEY_CTX_new(key.as_ptr(), ptr::null_mut()) };
    if raw.is_null() {
        bail!("OpenSSL could not use the key: {}", ErrorStack::get());
    }
    let ctx = Ctx(raw);
    let (mut ciphertext_len, mut secret_len) = (0usize, 0usize);
    // SAFETY: the context is live. With null buffers OpenSSL only reports
    // the two lengths.
    let sized = unsafe {
        ffi::EVP_PKEY_encapsulate_init(ctx.0, ptr::null()) == 1
            && ffi::EVP_PKEY_encapsulate(
                ctx.0,
                ptr::null_mut(),
                &mut ciphertext_len,
                ptr::null_mut(),
                &mut secret_len,
            ) == 1
    };
    if !sized {
        bail!(
            "key encapsulation is not possible with this key: {}",
            ErrorStack::get()
        );
    }
    let mut ciphertext = vec![0u8; ciphertext_len];
    let mut secret = Zeroizing::new(vec![0u8; secret_len]);
    // SAFETY: both buffers have the lengths OpenSSL asked for, and the
    // length arguments say so.
    let done = unsafe {
        ffi::EVP_PKEY_encapsulate(
            ctx.0,
            ciphertext.as_mut_ptr(),
            &mut ciphertext_len,
            secret.as_mut_ptr(),
            &mut secret_len,
        ) == 1
    };
    if !done {
        bail!("key encapsulation failed: {}", ErrorStack::get());
    }
    ciphertext.truncate(ciphertext_len);
    secret.truncate(secret_len);
    Ok((ciphertext, secret))
}

/// ML-KEM decapsulation. A ciphertext of the right length that was made
/// for another key, or was altered, gives a different secret and no
/// error: that is how ML-KEM is defined. The caller finds out when the
/// data it protects fails to authenticate.
pub fn decapsulate(key: &PKeyRef<Private>, ciphertext: &[u8]) -> Result<Zeroizing<Vec<u8>>> {
    // SAFETY: `key` is a live key. A null engine selects the default.
    let raw = unsafe { ffi::EVP_PKEY_CTX_new(key.as_ptr(), ptr::null_mut()) };
    if raw.is_null() {
        bail!("OpenSSL could not use the key: {}", ErrorStack::get());
    }
    let ctx = Ctx(raw);
    let mut secret_len = 0usize;
    // SAFETY: the context is live, `ciphertext` is valid for its length,
    // and a null output buffer makes OpenSSL report the secret's length.
    let sized = unsafe {
        ffi::EVP_PKEY_decapsulate_init(ctx.0, ptr::null()) == 1
            && ffi::EVP_PKEY_decapsulate(
                ctx.0,
                ptr::null_mut(),
                &mut secret_len,
                ciphertext.as_ptr(),
                ciphertext.len(),
            ) == 1
    };
    if !sized {
        bail!(
            "key decapsulation is not possible with this key: {}",
            ErrorStack::get()
        );
    }
    let mut secret = Zeroizing::new(vec![0u8; secret_len]);
    // SAFETY: `secret` has the length OpenSSL asked for.
    let done = unsafe {
        ffi::EVP_PKEY_decapsulate(
            ctx.0,
            secret.as_mut_ptr(),
            &mut secret_len,
            ciphertext.as_ptr(),
            ciphertext.len(),
        ) == 1
    };
    if !done {
        let _ = ErrorStack::get();
        bail!("the key ciphertext is not valid for this key");
    }
    secret.truncate(secret_len);
    Ok(secret)
}

pub fn x25519_generate() -> Result<PKey<Private>> {
    Ok(PKey::generate_x25519()?)
}

pub fn x25519_public_bytes<T: HasPublic>(key: &PKeyRef<T>) -> Result<Vec<u8>> {
    Ok(key.raw_public_key()?)
}

pub fn x25519_public_from_bytes(bytes: &[u8]) -> Result<PKey<Public>> {
    PKey::public_key_from_raw_bytes(bytes, Id::X25519).map_err(|_| {
        let _ = ErrorStack::get();
        anyhow!("not a valid X25519 public key")
    })
}

/// X25519 shared secret. OpenSSL refuses the degenerate public keys that
/// would give an all-zero result.
pub fn x25519_shared<T: HasPublic>(
    mine: &PKeyRef<Private>,
    theirs: &PKeyRef<T>,
) -> Result<Zeroizing<Vec<u8>>> {
    let mut deriver = Deriver::new(mine)?;
    deriver.set_peer(theirs)?;
    Ok(Zeroizing::new(deriver.derive_to_vec()?))
}

/// HKDF (RFC 5869), extract then expand.
pub fn hkdf(
    hash: Hash,
    secret: &[u8],
    salt: &[u8],
    info: &[u8],
    length: usize,
) -> Result<Zeroizing<Vec<u8>>> {
    let mut ctx = PkeyCtx::new_id(Id::HKDF)?;
    ctx.derive_init()?;
    ctx.set_hkdf_md(hash.md())?;
    ctx.set_hkdf_key(secret)?;
    if !salt.is_empty() {
        ctx.set_hkdf_salt(salt)?;
    }
    ctx.add_hkdf_info(info)?;
    let mut out = Zeroizing::new(vec![0u8; length]);
    ctx.derive(Some(out.as_mut_slice()))?;
    Ok(out)
}

/// AES-256-GCM. Returns the ciphertext followed by the 16-byte tag.
pub fn aead_seal(key: &[u8], nonce: &[u8], aad: &[u8], plaintext: &[u8]) -> Result<Vec<u8>> {
    if key.len() != AEAD_KEY_LEN || nonce.len() != AEAD_NONCE_LEN {
        bail!("wrong key or nonce length for AES-256-GCM");
    }
    let mut crypter = Crypter::new(Cipher::aes_256_gcm(), Mode::Encrypt, key, Some(nonce))?;
    crypter.aad_update(aad)?;
    let mut out = vec![0u8; plaintext.len() + AEAD_TAG_LEN];
    let mut written = crypter.update(plaintext, &mut out)?;
    written += crypter.finalize(&mut out[written..])?;
    out.truncate(written);
    let mut tag = [0u8; AEAD_TAG_LEN];
    crypter.get_tag(&mut tag)?;
    out.extend_from_slice(&tag);
    Ok(out)
}

/// Opens what [`aead_seal`] made. Fails if the key, the nonce, the extra
/// data or a single bit of the ciphertext differ.
pub fn aead_open(
    key: &[u8],
    nonce: &[u8],
    aad: &[u8],
    sealed: &[u8],
) -> Result<Zeroizing<Vec<u8>>> {
    if key.len() != AEAD_KEY_LEN || nonce.len() != AEAD_NONCE_LEN {
        bail!("wrong key or nonce length for AES-256-GCM");
    }
    if sealed.len() < AEAD_TAG_LEN {
        bail!("encrypted data is too short");
    }
    let (ciphertext, tag) = sealed.split_at(sealed.len() - AEAD_TAG_LEN);
    let mut crypter = Crypter::new(Cipher::aes_256_gcm(), Mode::Decrypt, key, Some(nonce))?;
    crypter.aad_update(aad)?;
    crypter.set_tag(tag)?;
    let mut out = Zeroizing::new(vec![0u8; ciphertext.len() + AEAD_TAG_LEN]);
    let mut written = crypter.update(ciphertext, &mut out)?;
    match crypter.finalize(&mut out[written..]) {
        Ok(more) => written += more,
        Err(_) => {
            let _ = ErrorStack::get();
            bail!("authentication failed");
        }
    }
    out.truncate(written);
    Ok(out)
}

/// A running hash, for files that do not fit in memory.
pub struct Digest(Hasher);

impl Digest {
    pub fn new(hash: Hash) -> Result<Digest> {
        Ok(Digest(Hasher::new(hash.digest())?))
    }

    pub fn update(&mut self, data: &[u8]) -> Result<()> {
        Ok(self.0.update(data)?)
    }

    pub fn finish(mut self) -> Result<Vec<u8>> {
        Ok(self.0.finish()?.to_vec())
    }
}

pub fn hash(hash: Hash, data: &[u8]) -> Result<Vec<u8>> {
    let mut digest = Digest::new(hash)?;
    digest.update(data)?;
    digest.finish()
}

/// Bytes from OpenSSL's random generator.
pub fn random(buffer: &mut [u8]) -> Result<()> {
    Ok(openssl::rand::rand_bytes(buffer)?)
}

/// Compare two byte strings without stopping at the first difference.
pub fn same_bytes(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && openssl::memcmp::eq(a, b)
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// True when the tests that need ML-DSA and ML-KEM can run here. They
/// are skipped where OpenSSL is older than 3.5, such as on the CI runners.
#[cfg(test)]
pub fn post_quantum_available() -> bool {
    let available = supports("ML-DSA-65") && supports("ML-KEM-768");
    if !available {
        eprintln!("skipped: {} has no ML-DSA or ML-KEM", library_version());
    }
    available
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_algorithm_is_reported_not_fatal() {
        assert!(!supports("NO-SUCH-ALGORITHM"));
        let error = generate("NO-SUCH-ALGORITHM").unwrap_err().to_string();
        assert!(error.contains("OpenSSL 3.5"), "{error}");
    }

    #[test]
    fn ml_dsa_sizes_are_those_of_fips_204() {
        if !post_quantum_available() {
            return;
        }
        // Table 2 of FIPS 204: public key and signature sizes in bytes.
        for (algorithm, public_len, signature_len) in
            [("ML-DSA-65", 1952, 3309), ("ML-DSA-87", 2592, 4627)]
        {
            let key = generate(algorithm).unwrap();
            assert!(is_algorithm(&key, algorithm));
            assert_eq!(
                key.raw_public_key().unwrap().len(),
                public_len,
                "{algorithm}"
            );
            let signature = sign(&key, b"message").unwrap();
            assert_eq!(signature.len(), signature_len, "{algorithm}");
            assert!(verify(&key, b"message", &signature).unwrap());
            assert!(!verify(&key, b"another message", &signature).unwrap());
            assert!(!verify(&key, b"message", &signature[..100]).unwrap());
            let other = generate(algorithm).unwrap();
            assert!(!verify(&other, b"message", &signature).unwrap());
        }
    }

    #[test]
    fn ml_kem_sizes_are_those_of_fips_203() {
        if !post_quantum_available() {
            return;
        }
        // Table 3 of FIPS 203: encapsulation key, ciphertext and shared
        // secret sizes in bytes.
        for (algorithm, public_len, ciphertext_len) in
            [("ML-KEM-768", 1184, 1088), ("ML-KEM-1024", 1568, 1568)]
        {
            let key = generate(algorithm).unwrap();
            assert!(is_algorithm(&key, algorithm));
            assert_eq!(
                key.raw_public_key().unwrap().len(),
                public_len,
                "{algorithm}"
            );
            let (ciphertext, secret) = encapsulate(&key).unwrap();
            assert_eq!(ciphertext.len(), ciphertext_len, "{algorithm}");
            assert_eq!(secret.len(), 32);
            assert_eq!(*decapsulate(&key, &ciphertext).unwrap(), *secret);

            // Another key, or an altered ciphertext, gives another secret.
            let other = generate(algorithm).unwrap();
            assert_ne!(*decapsulate(&other, &ciphertext).unwrap(), *secret);
            let mut altered = ciphertext.clone();
            altered[0] ^= 1;
            assert_ne!(*decapsulate(&key, &altered).unwrap(), *secret);
            assert!(decapsulate(&key, &ciphertext[..10]).is_err());
        }
    }

    #[test]
    fn a_signing_key_cannot_encapsulate() {
        if !post_quantum_available() {
            return;
        }
        let key = generate("ML-DSA-65").unwrap();
        assert!(encapsulate(&key).is_err());
    }

    #[test]
    fn x25519_agrees() {
        let (a, b) = (x25519_generate().unwrap(), x25519_generate().unwrap());
        let b_public = x25519_public_from_bytes(&x25519_public_bytes(&b).unwrap()).unwrap();
        let a_public = x25519_public_from_bytes(&x25519_public_bytes(&a).unwrap()).unwrap();
        assert_eq!(
            *x25519_shared(&a, &b_public).unwrap(),
            *x25519_shared(&b, &a_public).unwrap()
        );
        assert!(x25519_public_from_bytes(&[1, 2, 3]).is_err());
    }

    #[test]
    fn hkdf_matches_rfc_5869_test_case_1() {
        let secret = [0x0b; 22];
        let salt: Vec<u8> = (0x00..=0x0c).collect();
        let info: Vec<u8> = (0xf0..=0xf9).collect();
        let out = hkdf(Hash::Sha256, &secret, &salt, &info, 42).unwrap();
        assert_eq!(
            hex(&out),
            "3cb25f25faacd57a90434f64d0362f2a2d2d0a90cf1a5a4c5db02d56ecc4c5bf34007208d5b887185865"
        );
    }

    #[test]
    fn aes_gcm_matches_the_nist_test_vector() {
        // Test case 14 of the GCM specification (McGrew and Viega): a zero
        // key, a zero nonce and one zero block.
        let sealed = aead_seal(&[0u8; 32], &[0u8; 12], b"", &[0u8; 16]).unwrap();
        assert_eq!(
            hex(&sealed),
            "cea7403d4d606b6e074ec5d3baf39d18d0d1c8a799996bf0265b98b5d48ab919"
        );
        assert_eq!(
            *aead_open(&[0u8; 32], &[0u8; 12], b"", &sealed).unwrap(),
            [0u8; 16]
        );
    }

    #[test]
    fn aead_rejects_any_change() {
        let (key, nonce) = ([7u8; 32], [9u8; 12]);
        let sealed = aead_seal(&key, &nonce, b"header", b"model weights").unwrap();
        assert_eq!(
            *aead_open(&key, &nonce, b"header", &sealed).unwrap(),
            *b"model weights"
        );
        assert!(aead_open(&key, &nonce, b"other header", &sealed).is_err());
        assert!(aead_open(&[8u8; 32], &nonce, b"header", &sealed).is_err());
        assert!(aead_open(&key, &[1u8; 12], b"header", &sealed).is_err());
        for i in 0..sealed.len() {
            let mut altered = sealed.clone();
            altered[i] ^= 0x80;
            assert!(
                aead_open(&key, &nonce, b"header", &altered).is_err(),
                "byte {i}"
            );
        }
        assert!(aead_open(&key, &nonce, b"header", &sealed[..5]).is_err());
    }

    #[test]
    fn sha256_of_abc() {
        assert_eq!(
            hex(&hash(Hash::Sha256, b"abc").unwrap()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
