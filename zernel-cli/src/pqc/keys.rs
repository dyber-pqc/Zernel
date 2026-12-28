// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! Keys, and the folder they are kept in.
//!
//! A named key is three key pairs: one ML-DSA pair for signing, and an
//! ML-KEM pair plus an X25519 pair for encryption (see `seal.rs` for why
//! two). They are stored as standard PEM text, private keys as PKCS #8 and
//! public keys as SubjectPublicKeyInfo, so `openssl pkey` can read them:
//!
//!   NAME.key.pem   the private keys, readable by the owner only
//!   NAME.pub.pem   the public keys, to hand to others
//!
//! The signing key is first in each file. OpenSSL's command line tools
//! read the first key of a file, so `openssl pkeyutl -verify -pubin -inkey
//! NAME.pub.pem` checks a signature without any Zernel software.
//!
//! `NAME.key.json` is what `zernel pqc keygen` wrote up to version 0.1.0: a
//! random 256-bit secret, not a key pair. It is only read to decrypt files
//! from that time.

use super::ossl::{self, Hash};
use anyhow::{anyhow, bail, Context, Result};
use base64::Engine;
use openssl::pkey::{PKey, Private, Public};
use std::path::{Path, PathBuf};
use zeroize::Zeroizing;

/// The algorithms that go together at one security strength.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Level {
    /// NIST security category: 3 or 5.
    pub number: u8,
    pub signature: &'static str,
    pub kem: &'static str,
    pub hash: Hash,
}

/// The default. Category 3 is what NIST recommends for general use.
pub const LEVEL_3: Level = Level {
    number: 3,
    signature: "ML-DSA-65",
    kem: "ML-KEM-768",
    hash: Hash::Sha256,
};
/// The parameter sets CNSA 2.0 names: ML-DSA-87, ML-KEM-1024, SHA-512.
pub const LEVEL_5: Level = Level {
    number: 5,
    signature: "ML-DSA-87",
    kem: "ML-KEM-1024",
    hash: Hash::Sha512,
};
pub const LEVELS: [Level; 2] = [LEVEL_3, LEVEL_5];

impl Level {
    pub fn from_number(number: u8) -> Result<Level> {
        LEVELS
            .into_iter()
            .find(|level| level.number == number)
            .ok_or_else(|| anyhow!("unknown level {number}: use 3 or 5"))
    }

    /// How the encryption of this level is named in file headers.
    pub fn kem_label(&self) -> String {
        format!("X25519+{}", self.kem)
    }

    pub fn kdf_label(&self) -> &'static str {
        match self.hash {
            Hash::Sha256 => "HKDF-SHA256",
            Hash::Sha512 => "HKDF-SHA512",
        }
    }
}

pub struct PrivateKeys {
    pub level: Level,
    pub sign: PKey<Private>,
    pub kem: PKey<Private>,
    pub x25519: PKey<Private>,
}

pub struct PublicKeys {
    pub level: Level,
    pub sign: PKey<Public>,
    pub kem: PKey<Public>,
    pub x25519: PKey<Public>,
}

/// The PEM blocks of a file, in order.
fn pem_blocks(text: &[u8]) -> Vec<String> {
    let text = String::from_utf8_lossy(text);
    let mut blocks = Vec::new();
    let mut current: Option<String> = None;
    for line in text.lines() {
        let line = line.trim_end();
        if line.starts_with("-----BEGIN ") {
            current = Some(String::new());
        }
        if let Some(block) = current.as_mut() {
            block.push_str(line);
            block.push('\n');
            if line.starts_with("-----END ") {
                blocks.push(current.take().unwrap_or_default());
            }
        }
    }
    blocks
}

const LAYOUT: &str =
    "a Zernel key file holds an ML-DSA key, an ML-KEM key and an X25519 key, in that order";

fn level_of<T>(sign: &PKey<T>, kem: &PKey<T>, x25519: &PKey<T>) -> Result<Level> {
    let level = LEVELS
        .into_iter()
        .find(|level| ossl::is_algorithm(sign, level.signature))
        .ok_or_else(|| anyhow!("the first key is not ML-DSA-65 or ML-DSA-87: {LAYOUT}"))?;
    if !ossl::is_algorithm(kem, level.kem) {
        bail!("the second key is not {}: {LAYOUT}", level.kem);
    }
    if !ossl::is_algorithm(x25519, "X25519") {
        bail!("the third key is not X25519: {LAYOUT}");
    }
    Ok(level)
}

fn unreadable(what: &str) -> anyhow::Error {
    // The usual reason is a library that does not know the algorithm.
    let _ = openssl::error::ErrorStack::get();
    anyhow!(
        "could not read the {what} key. ML-DSA and ML-KEM keys need OpenSSL 3.5 or later, and this system has {}",
        ossl::library_version()
    )
}

impl PrivateKeys {
    pub fn generate(level: Level) -> Result<PrivateKeys> {
        Ok(PrivateKeys {
            level,
            sign: ossl::generate(level.signature)?,
            kem: ossl::generate(level.kem)?,
            x25519: ossl::x25519_generate()?,
        })
    }

    pub fn to_pem(&self) -> Result<Zeroizing<Vec<u8>>> {
        let mut pem = Zeroizing::new(Vec::new());
        for key in [&self.sign, &self.kem, &self.x25519] {
            pem.extend_from_slice(&Zeroizing::new(key.private_key_to_pem_pkcs8()?));
        }
        Ok(pem)
    }

    pub fn from_pem(pem: &[u8]) -> Result<PrivateKeys> {
        let blocks = pem_blocks(pem);
        if blocks.len() != 3 {
            bail!(
                "expected three private keys, found {}: {LAYOUT}",
                blocks.len()
            );
        }
        let read = |index: usize, what: &str| {
            PKey::private_key_from_pem(blocks[index].as_bytes()).map_err(|_| unreadable(what))
        };
        let (sign, kem, x25519) = (read(0, "signing")?, read(1, "ML-KEM")?, read(2, "X25519")?);
        let level = level_of(&sign, &kem, &x25519)?;
        Ok(PrivateKeys {
            level,
            sign,
            kem,
            x25519,
        })
    }

    pub fn public_pem(&self) -> Result<Vec<u8>> {
        let mut pem = Vec::new();
        for key in [&self.sign, &self.kem, &self.x25519] {
            pem.extend_from_slice(&key.public_key_to_pem()?);
        }
        Ok(pem)
    }

    pub fn public(&self) -> Result<PublicKeys> {
        PublicKeys::from_pem(&self.public_pem()?)
    }
}

impl PublicKeys {
    pub fn from_pem(pem: &[u8]) -> Result<PublicKeys> {
        let blocks = pem_blocks(pem);
        if blocks.len() != 3 {
            bail!(
                "expected three public keys, found {}: {LAYOUT}",
                blocks.len()
            );
        }
        let read = |index: usize, what: &str| {
            PKey::public_key_from_pem(blocks[index].as_bytes()).map_err(|_| unreadable(what))
        };
        let (sign, kem, x25519) = (read(0, "signing")?, read(1, "ML-KEM")?, read(2, "X25519")?);
        let level = level_of(&sign, &kem, &x25519)?;
        Ok(PublicKeys {
            level,
            sign,
            kem,
            x25519,
        })
    }

    /// Names the signing key: SHA-256 of its public key in DER form.
    pub fn sign_id(&self) -> Result<String> {
        Ok(ossl::hex(&ossl::hash(
            Hash::Sha256,
            &self.sign.public_key_to_der()?,
        )?))
    }

    /// Names the encryption keys: SHA-256 over both public keys.
    pub fn seal_id(&self) -> Result<String> {
        let mut both = self.kem.public_key_to_der()?;
        both.extend_from_slice(&self.x25519.public_key_to_der()?);
        Ok(ossl::hex(&ossl::hash(Hash::Sha256, &both)?))
    }
}

/// The first characters of a key id, as shown to people.
pub fn short(id: &str) -> &str {
    id.get(..16).unwrap_or(id)
}

/// Key names become file names, so they may not contain anything a path
/// could be built from.
pub fn check_name(name: &str) -> Result<()> {
    let mut chars = name.chars();
    let first_ok = chars.next().is_some_and(|c| c.is_ascii_alphanumeric());
    let rest_ok = chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'));
    if !first_ok || !rest_ok || name.len() > 64 {
        bail!("key name '{name}' is not usable: use letters, digits, '.', '_' and '-', starting with a letter or digit");
    }
    Ok(())
}

/// What the store holds under one name.
pub struct Listed {
    pub name: String,
    pub kind: Kind,
}

pub enum Kind {
    /// Private and public keys.
    Pair(PublicKeys),
    /// Somebody else's public keys.
    PublicOnly(PublicKeys),
    /// A key file that could not be read, with the reason.
    Unreadable(String),
    /// A 256-bit secret written by zernel 0.1.0.
    Legacy,
}

pub struct Store {
    dir: PathBuf,
}

impl Store {
    pub fn default_dir() -> PathBuf {
        dirs::home_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(".zernel")
            .join("pqc")
    }

    pub fn at(dir: impl Into<PathBuf>) -> Store {
        Store { dir: dir.into() }
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn private_path(&self, name: &str) -> PathBuf {
        self.dir.join(format!("{name}.key.pem"))
    }

    pub fn public_path(&self, name: &str) -> PathBuf {
        self.dir.join(format!("{name}.pub.pem"))
    }

    pub fn legacy_path(&self, name: &str) -> PathBuf {
        self.dir.join(format!("{name}.key.json"))
    }

    fn create_dir(&self) -> Result<()> {
        if self.dir.is_dir() {
            return Ok(());
        }
        std::fs::create_dir_all(&self.dir)
            .with_context(|| format!("could not create {}", self.dir.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&self.dir, std::fs::Permissions::from_mode(0o700))?;
        }
        Ok(())
    }

    /// Store a new key pair. The private key file is created readable by
    /// its owner only; it never exists with wider permissions.
    pub fn save(&self, name: &str, keys: &PrivateKeys, replace: bool) -> Result<()> {
        check_name(name)?;
        self.create_dir()?;
        let (private_path, public_path) = (self.private_path(name), self.public_path(name));
        if private_path.exists() || public_path.exists() {
            if !replace {
                bail!("a key named '{name}' exists already. Choose another name, or pass --force to replace it. Files signed or encrypted with the old key need the old key.");
            }
            let _ = std::fs::remove_file(&private_path);
            let _ = std::fs::remove_file(&public_path);
        }
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options
            .open(&private_path)
            .with_context(|| format!("could not create {}", private_path.display()))?;
        std::io::Write::write_all(&mut file, &keys.to_pem()?)?;
        std::fs::write(&public_path, keys.public_pem()?)
            .with_context(|| format!("could not write {}", public_path.display()))?;
        Ok(())
    }

    pub fn load_private(&self, name: &str) -> Result<PrivateKeys> {
        check_name(name)?;
        let path = self.private_path(name);
        if !path.exists() {
            if self.legacy_path(name).exists() {
                bail!("'{name}' is a key from zernel 0.1.0. It can only decrypt files from that version. Make a new key: zernel pqc keygen --name <new-name>");
            }
            if self.public_path(name).exists() {
                bail!("only the public keys of '{name}' are here. This needs the private keys.");
            }
            bail!("no key named '{name}'. Make one: zernel pqc keygen --name {name}");
        }
        let pem = Zeroizing::new(
            std::fs::read(&path).with_context(|| format!("could not read {}", path.display()))?,
        );
        PrivateKeys::from_pem(&pem).with_context(|| format!("in {}", path.display()))
    }

    pub fn load_public(&self, name: &str) -> Result<PublicKeys> {
        check_name(name)?;
        let path = self.public_path(name);
        if !path.exists() {
            bail!("no key named '{name}'. Make one: zernel pqc keygen --name {name}");
        }
        read_public(&path)
    }

    /// Add somebody else's public keys under `name`.
    pub fn import(&self, name: &str, pem: &[u8]) -> Result<PublicKeys> {
        check_name(name)?;
        let keys = PublicKeys::from_pem(pem)?;
        self.create_dir()?;
        let path = self.public_path(name);
        if path.exists() || self.private_path(name).exists() {
            bail!("a key named '{name}' exists already");
        }
        std::fs::write(&path, pem)
            .with_context(|| format!("could not write {}", path.display()))?;
        Ok(keys)
    }

    /// Everything in the store, sorted by name.
    pub fn list(&self) -> Vec<Listed> {
        let mut found = Vec::new();
        let Ok(entries) = std::fs::read_dir(&self.dir) else {
            return found;
        };
        let mut files: Vec<String> = entries
            .flatten()
            .filter_map(|entry| entry.file_name().into_string().ok())
            .collect();
        files.sort();
        for file in &files {
            if let Some(name) = file.strip_suffix(".pub.pem") {
                let has_private = self.private_path(name).exists();
                let kind = match read_public(&self.public_path(name)) {
                    Ok(keys) if has_private => Kind::Pair(keys),
                    Ok(keys) => Kind::PublicOnly(keys),
                    Err(error) => Kind::Unreadable(format!("{error:#}")),
                };
                found.push(Listed {
                    name: name.to_string(),
                    kind,
                });
            } else if let Some(name) = file.strip_suffix(".key.json") {
                found.push(Listed {
                    name: name.to_string(),
                    kind: Kind::Legacy,
                });
            }
        }
        found
    }

    /// The 256-bit secret of a key file from zernel 0.1.0.
    pub fn load_legacy_secret(&self, name: &str) -> Result<Zeroizing<Vec<u8>>> {
        check_name(name)?;
        let path = self.legacy_path(name);
        let text =
            Zeroizing::new(std::fs::read_to_string(&path).with_context(|| {
                format!("no zernel 0.1.0 key named '{name}' ({})", path.display())
            })?);
        let json: serde_json::Value =
            serde_json::from_str(&text).with_context(|| format!("in {}", path.display()))?;
        let encoded = json["secret_key"]
            .as_str()
            .ok_or_else(|| anyhow!("{} has no secret_key", path.display()))?;
        let secret = Zeroizing::new(
            base64::engine::general_purpose::STANDARD
                .decode(encoded)
                .with_context(|| format!("in {}", path.display()))?,
        );
        if secret.len() != ossl::AEAD_KEY_LEN {
            bail!("{} does not hold a 256-bit key", path.display());
        }
        Ok(secret)
    }
}

pub fn read_public(path: &Path) -> Result<PublicKeys> {
    let pem = std::fs::read(path).with_context(|| format!("could not read {}", path.display()))?;
    PublicKeys::from_pem(&pem).with_context(|| format!("in {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_names_cannot_leave_the_store() {
        for good in ["default", "prod-2026", "a.b_c", "7"] {
            assert!(check_name(good).is_ok(), "{good}");
        }
        for bad in ["", "../x", "a/b", "a\\b", ".hidden", "-flag", "a b", "é"] {
            assert!(check_name(bad).is_err(), "{bad}");
        }
        assert!(check_name(&"a".repeat(65)).is_err());
    }

    #[test]
    fn pem_blocks_are_split_in_order() {
        let text = b"junk\n-----BEGIN A-----\nAAAA\n-----END A-----\n\n-----BEGIN B-----\r\nBBBB\r\n-----END B-----\r\n";
        let blocks = pem_blocks(text);
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0], "-----BEGIN A-----\nAAAA\n-----END A-----\n");
        assert!(blocks[1].starts_with("-----BEGIN B-----\nBBBB\n"));
    }

    #[test]
    fn keys_survive_the_store_and_keep_their_ids() {
        if !ossl::post_quantum_available() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let store = Store::at(dir.path().join("pqc"));
        for level in LEVELS {
            let name = format!("level{}", level.number);
            let keys = PrivateKeys::generate(level).unwrap();
            store.save(&name, &keys, false).unwrap();
            assert!(
                store.save(&name, &keys, false).is_err(),
                "must not overwrite"
            );

            let loaded = store.load_private(&name).unwrap();
            assert_eq!(loaded.level, level);
            let (a, b) = (keys.public().unwrap(), store.load_public(&name).unwrap());
            assert_eq!(a.sign_id().unwrap(), b.sign_id().unwrap());
            assert_eq!(a.seal_id().unwrap(), b.seal_id().unwrap());
            assert_eq!(a.sign_id().unwrap().len(), 64);
            assert_ne!(a.sign_id().unwrap(), a.seal_id().unwrap());

            // The loaded private key signs for the original public key.
            let signature = ossl::sign(&loaded.sign, b"m").unwrap();
            assert!(ossl::verify(&a.sign, b"m", &signature).unwrap());
        }
        let listed = store.list();
        assert_eq!(listed.len(), 2);
        assert!(matches!(listed[0].kind, Kind::Pair(_)));
    }

    #[cfg(unix)]
    #[test]
    fn the_private_key_file_is_for_its_owner_only() {
        if !ossl::post_quantum_available() {
            return;
        }
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let store = Store::at(dir.path().join("pqc"));
        store
            .save("k", &PrivateKeys::generate(LEVEL_3).unwrap(), false)
            .unwrap();
        let mode = |path: &Path| std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode(&store.private_path("k")), 0o600);
        assert_eq!(mode(store.dir()), 0o700);
    }

    #[test]
    fn a_key_file_with_the_wrong_keys_is_refused() {
        if !ossl::post_quantum_available() {
            return;
        }
        let keys = PrivateKeys::generate(LEVEL_3).unwrap();
        let other = PrivateKeys::generate(LEVEL_5).unwrap();

        // Two keys instead of three.
        let mut pem = keys.sign.public_key_to_pem().unwrap();
        pem.extend_from_slice(&keys.kem.public_key_to_pem().unwrap());
        assert!(PublicKeys::from_pem(&pem).is_err());

        // An ML-KEM key of another level.
        let mut pem = keys.sign.public_key_to_pem().unwrap();
        pem.extend_from_slice(&other.kem.public_key_to_pem().unwrap());
        pem.extend_from_slice(&keys.x25519.public_key_to_pem().unwrap());
        assert!(PublicKeys::from_pem(&pem).is_err());

        // Keys in the wrong order.
        let mut pem = keys.kem.public_key_to_pem().unwrap();
        pem.extend_from_slice(&keys.sign.public_key_to_pem().unwrap());
        pem.extend_from_slice(&keys.x25519.public_key_to_pem().unwrap());
        assert!(PublicKeys::from_pem(&pem).is_err());
    }

    #[test]
    fn importing_public_keys() {
        if !ossl::post_quantum_available() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let store = Store::at(dir.path());
        let theirs = PrivateKeys::generate(LEVEL_3).unwrap();
        let imported = store
            .import("partner", &theirs.public_pem().unwrap())
            .unwrap();
        assert_eq!(
            imported.sign_id().unwrap(),
            theirs.public().unwrap().sign_id().unwrap()
        );
        assert!(store
            .import("partner", &theirs.public_pem().unwrap())
            .is_err());
        assert!(store.import("bad", b"not a key").is_err());
        assert!(store.load_private("partner").is_err());
        assert!(matches!(store.list()[0].kind, Kind::PublicOnly(_)));
    }
}
