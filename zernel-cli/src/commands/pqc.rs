// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! zernel pqc: post-quantum signatures and encryption for files.
//!
//! - Signatures: ML-DSA (FIPS 204)
//! - Encryption: ML-KEM (FIPS 203) together with X25519, then AES-256-GCM
//!
//! The cryptography is done by the system's OpenSSL, which needs to be
//! 3.5 or later. This file is only the command line: see `crate::pqc`.
//!
//! `scan`, `fixes`, `fix`, `revert` and their relatives are the command
//! line of the readiness daemon `zernel-pqcd`: see `crate::pqc::readiness`.

use crate::pqc::keys::{self, Kind, Level, PrivateKeys, PublicKeys, Store, LEVELS};
use crate::pqc::{ossl, readiness, seal, sign};
use anyhow::{anyhow, bail, Context, Result};
use clap::Subcommand;
use std::path::{Path, PathBuf};

#[derive(Subcommand)]
pub enum PqcCommands {
    /// Show which algorithms this system provides, and the key store
    Status,
    /// Generate signing and encryption keys (ML-DSA, ML-KEM, X25519)
    Keygen {
        /// Name of the new key
        #[arg(long, default_value = "default")]
        name: String,
        /// Strength: 3 (ML-DSA-65, ML-KEM-768) or 5 (ML-DSA-87, ML-KEM-1024)
        #[arg(long, default_value_t = 3)]
        level: u8,
        /// Replace a key of the same name
        #[arg(long)]
        force: bool,
    },
    /// Sign a file or folder with ML-DSA
    Sign {
        /// File or folder to sign
        path: String,
        /// Name of the key to sign with
        #[arg(long, default_value = "default")]
        key: String,
    },
    /// Check the signature of a file or folder. Fails unless it is valid
    Verify {
        /// File or folder to check
        path: String,
        /// The signer's public key file. Without it, the key store is searched
        #[arg(long = "pub", value_name = "FILE")]
        public: Option<PathBuf>,
    },
    /// Encrypt a file to a public key (ML-KEM with X25519, AES-256-GCM)
    Encrypt {
        /// File to encrypt
        path: String,
        /// Name of the key to encrypt to
        #[arg(long, default_value = "default")]
        key: String,
        /// Encrypt to this public key file instead
        #[arg(long = "pub", value_name = "FILE")]
        public: Option<PathBuf>,
        /// Delete the original once the encrypted file is written
        #[arg(long)]
        remove: bool,
    },
    /// Decrypt a file
    Decrypt {
        /// Encrypted file (.zernel-enc)
        path: String,
        /// Name of the key to decrypt with
        #[arg(long, default_value = "default")]
        key: String,
        /// Where to write the decrypted file
        #[arg(long, short, value_name = "FILE")]
        output: Option<PathBuf>,
        /// Delete the encrypted file once the decrypted file is written
        #[arg(long)]
        remove: bool,
    },
    /// List the keys in the key store
    Keys,
    /// Add somebody else's public keys to the key store
    Import {
        /// Their public key file (NAME.pub.pem)
        file: PathBuf,
        /// Name to keep it under
        #[arg(long)]
        name: String,
    },
    /// Show the firmware and Secure Boot state of this machine
    #[command(alias = "boot-verify")]
    BootStatus,
    /// Scan this machine's cryptography for what a quantum computer could break
    Scan {
        /// Print the report as JSON
        #[arg(long)]
        json: bool,
    },
    /// Show the newest scan without scanning again
    Report {
        /// Print the report as JSON
        #[arg(long)]
        json: bool,
    },
    /// List the keys and certificates the newest scan found
    Inventory {
        /// Print the list as JSON
        #[arg(long)]
        json: bool,
    },
    /// List the fixes Zernel can apply, each with a way back
    Fixes {
        /// Print the list as JSON
        #[arg(long)]
        json: bool,
    },
    /// Apply a fix from `zernel pqc fixes`
    Fix {
        /// Name of the fix
        id: String,
        /// Apply without being asked first
        #[arg(long, short)]
        yes: bool,
    },
    /// Take a fix out again
    Revert {
        /// Name of the fix
        id: String,
    },
    /// Show past readiness scores and the fixes applied or taken out
    History {
        /// How many of each to show
        #[arg(long, default_value_t = 20)]
        limit: u32,
        /// Print the history as JSON
        #[arg(long)]
        json: bool,
    },
    /// Sign every saved model that has no signature
    SignModels {
        /// Name of the key to sign with
        #[arg(long, default_value = "default")]
        key: String,
        /// Take away the signatures this key made instead
        #[arg(long)]
        remove: bool,
    },
}

/// The key store: `~/.zernel/pqc`, or `ZERNEL_PQC_DIR` if that is set.
fn store() -> Store {
    match std::env::var_os("ZERNEL_PQC_DIR") {
        Some(dir) if !dir.is_empty() => Store::at(PathBuf::from(dir)),
        _ => Store::at(Store::default_dir()),
    }
}

/// The real location of `path`, so that `model`, `./model` and `model/`
/// mean the same thing.
fn resolve(path: &str) -> Result<PathBuf> {
    std::fs::canonicalize(path).map_err(|_| anyhow!("not found: {path}"))
}

fn describe(level: Level) -> String {
    format!(
        "{} signatures, {} encryption",
        level.signature,
        level.kem_label()
    )
}

/// The public keys that signed `path`, from the key store.
fn signer_from_store(store: &Store, path: &Path) -> Result<(String, PublicKeys)> {
    let wanted = sign::signer_of(path)?;
    for listed in store.list() {
        if let Kind::Pair(public) | Kind::PublicOnly(public) = listed.kind {
            if public.sign_id()? == wanted {
                return Ok((listed.name, public));
            }
        }
    }
    bail!(
        "signed by a key that is not in your key store (id {}). Ask the signer for their public key file and pass it with --pub, or add it with: zernel pqc import <file> --name <name>",
        keys::short(&wanted)
    )
}

/// Check the signature of `path` against the key store. For other
/// commands that want to report on a signature.
pub fn check_signature(path: &Path) -> Result<(String, sign::Verified)> {
    let store = store();
    let (name, signer) = signer_from_store(&store, path)?;
    Ok((name, sign::verify(path, &signer)?))
}

/// How many usable keys the key store holds, and whether this system can
/// do ML-DSA and ML-KEM at all. For `zernel secure scan`.
pub fn summary() -> (bool, usize) {
    let available = LEVELS
        .iter()
        .all(|l| ossl::supports(l.signature) && ossl::supports(l.kem));
    let usable = store()
        .list()
        .iter()
        .filter(|listed| matches!(listed.kind, Kind::Pair(_)))
        .count();
    (available, usable)
}

fn status() -> Result<()> {
    let store = store();
    println!("Zernel post-quantum tools");
    println!("{}", "=".repeat(50));
    println!("  Library:     {}", ossl::library_version());
    for level in LEVELS {
        let ok = ossl::supports(level.signature) && ossl::supports(level.kem);
        println!(
            "  Level {}:     {}, {} with X25519: {}",
            level.number,
            level.signature,
            level.kem,
            if ok { "available" } else { "NOT available" }
        );
    }
    let available = ossl::supports(LEVELS[0].signature) && ossl::supports(LEVELS[0].kem);
    println!("  File cipher: AES-256-GCM");
    println!("  Key store:   {}", store.dir().display());
    let listed = store.list();
    let pairs = listed
        .iter()
        .filter(|l| matches!(l.kind, Kind::Pair(_)))
        .count();
    let others = listed
        .iter()
        .filter(|l| matches!(l.kind, Kind::PublicOnly(_)))
        .count();
    let legacy = listed
        .iter()
        .filter(|l| matches!(l.kind, Kind::Legacy))
        .count();
    println!("  Keys:        {pairs} of your own, {others} public keys of others");
    if legacy > 0 {
        println!("               {legacy} from zernel 0.1.0, usable only to decrypt files from that version");
    }
    println!();
    if !available {
        println!("  ML-DSA and ML-KEM need OpenSSL 3.5 or later. Until this system has it,");
        println!("  zernel pqc cannot sign, verify, encrypt or decrypt.");
    } else if pairs == 0 {
        println!("  Make a key: zernel pqc keygen");
    } else {
        println!("  List them: zernel pqc keys");
    }
    Ok(())
}

fn keygen(name: &str, level: u8, force: bool) -> Result<()> {
    keys::check_name(name)?;
    let level = Level::from_number(level)?;
    let store = store();
    let new = PrivateKeys::generate(level)?;
    store.save(name, &new, force)?;
    let public = new.public()?;
    println!("Generated key '{name}' (level {})", level.number);
    println!(
        "  Signing:      {}, id {}",
        level.signature,
        keys::short(&public.sign_id()?)
    );
    println!(
        "  Encryption:   {}, id {}",
        level.kem_label(),
        keys::short(&public.seal_id()?)
    );
    println!("  Private keys: {}", store.private_path(name).display());
    println!("                Readable by you only. There is no other copy: back it up.");
    println!("  Public keys:  {}", store.public_path(name).display());
    println!("                Give this file to anyone who checks your signatures");
    println!("                or encrypts files for you.");
    println!();
    println!("Sign a model:   zernel pqc sign ./checkpoint --key {name}");
    Ok(())
}

fn sign_path(path: &str, key: &str) -> Result<()> {
    let target = resolve(path)?;
    let store = store();
    let private = store.load_private(key)?;
    let (signature, files) = sign::sign(&target, &private)?;
    println!("Signed {}", target.display());
    println!("  Files:     {files}");
    println!(
        "  Key:       {key} ({}, id {})",
        private.level.signature,
        keys::short(&private.public()?.sign_id()?)
    );
    println!("  Signature: {}", signature.display());
    println!(
        "  To check:  zernel pqc verify {path} --pub {}",
        store.public_path(key).display()
    );
    Ok(())
}

fn verify_path(path: &str, public: Option<PathBuf>) -> Result<()> {
    let target = resolve(path)?;
    let (who, signer) = match public {
        Some(file) => (file.display().to_string(), keys::read_public(&file)?),
        None => {
            let (name, signer) = signer_from_store(&store(), &target)?;
            (format!("key '{name}'"), signer)
        }
    };
    let verified = sign::verify(&target, &signer)?;
    println!("VALID: {} is what was signed", target.display());
    println!(
        "  Signed by: {who} ({}, id {})",
        verified.algorithm,
        keys::short(&verified.key_id)
    );
    println!(
        "  Signed at: {} (as stated by the signer)",
        verified.signed_at
    );
    println!("  Files:     {}", verified.files);
    Ok(())
}

fn encrypt_path(path: &str, key: &str, public: Option<PathBuf>, remove: bool) -> Result<()> {
    let source = resolve(path)?;
    let (who, recipient) = match public {
        Some(file) => (file.display().to_string(), keys::read_public(&file)?),
        None => (format!("key '{key}'"), store().load_public(key)?),
    };
    let mut name = source
        .file_name()
        .map(|n| n.to_os_string())
        .unwrap_or_default();
    name.push(".zernel-enc");
    let output = source.with_file_name(name);
    if output.exists() {
        bail!("{} exists already. Move it away first.", output.display());
    }
    let bytes = seal::encrypt(&source, &output, &recipient)?;
    println!("Encrypted {}", source.display());
    println!(
        "  For:      {who} ({}, id {})",
        recipient.level.kem_label(),
        keys::short(&recipient.seal_id()?)
    );
    println!("  Cipher:   AES-256-GCM, {bytes} bytes");
    println!("  Output:   {}", output.display());
    if remove {
        std::fs::remove_file(&source)
            .with_context(|| format!("could not delete {}", source.display()))?;
        println!("  Original: deleted. This is an ordinary delete: the data can stay on");
        println!("            the disk until something overwrites it.");
    } else {
        println!("  Original: kept. Pass --remove to delete it.");
    }
    println!("  Decrypt:  zernel pqc decrypt {}", output.display());
    Ok(())
}

fn decrypt_path(path: &str, key: &str, output: Option<PathBuf>, remove: bool) -> Result<()> {
    let source = resolve(path)?;
    let output = match output {
        Some(output) => output,
        None => {
            let name = source
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default();
            match name.strip_suffix(".zernel-enc") {
                Some(stem) if !stem.is_empty() => source.with_file_name(stem),
                _ => source.with_file_name(format!("{name}.decrypted")),
            }
        }
    };
    if output.exists() {
        bail!(
            "{} exists already. Move it away, or choose another place with --output.",
            output.display()
        );
    }
    let store = store();
    let bytes = if seal::is_current_format(&source)? {
        let private = store.load_private(key)?;
        seal::decrypt(&source, &output, &private)?
    } else {
        // Before version 2 an encrypted file had no header to tell it by.
        let secret = store.load_legacy_secret(key).map_err(|_| {
            anyhow!(
                "{} was not written by this version of zernel pqc. If it is from zernel 0.1.0, name the key it was encrypted with: --key <name>. '{key}' is not a key from that version.",
                source.display()
            )
        })?;
        let bytes = seal::decrypt_legacy(&source, &output, &secret)?;
        println!("Note: this file was encrypted by zernel 0.1.0 with a secret stored beside it.");
        println!(
            "      Encrypt it again with a new key: zernel pqc encrypt {}",
            output.display()
        );
        bytes
    };
    println!("Decrypted {}", source.display());
    println!("  Output: {} ({bytes} bytes)", output.display());
    if remove {
        std::fs::remove_file(&source)
            .with_context(|| format!("could not delete {}", source.display()))?;
        println!("  The encrypted file was deleted.");
    }
    Ok(())
}

fn list_keys() -> Result<()> {
    let store = store();
    println!("Keys in {}", store.dir().display());
    println!("{}", "=".repeat(60));
    let listed = store.list();
    if listed.is_empty() {
        println!("  None. Make one: zernel pqc keygen");
        return Ok(());
    }
    for item in listed {
        match item.kind {
            Kind::Pair(public) | Kind::PublicOnly(public) => {
                let own = store.private_path(&item.name).exists();
                println!("  {}", item.name);
                println!(
                    "    Holds:      {}",
                    if own {
                        "private and public keys"
                    } else {
                        "public keys only"
                    }
                );
                println!("    Algorithms: {}", describe(public.level));
                println!("    Signing id: {}", public.sign_id()?);
                println!("    Encrypt id: {}", public.seal_id()?);
                println!(
                    "    Public key: {}",
                    store.public_path(&item.name).display()
                );
            }
            Kind::Unreadable(reason) => {
                println!("  {}", item.name);
                println!("    Not readable: {reason}");
            }
            Kind::Legacy => {
                println!("  {}", item.name);
                println!("    From zernel 0.1.0: a stored 256-bit secret, not a key pair.");
                println!("    It can only decrypt files from that version.");
            }
        }
        println!();
    }
    Ok(())
}

fn import(file: &Path, name: &str) -> Result<()> {
    let pem = std::fs::read(file).with_context(|| format!("could not read {}", file.display()))?;
    let store = store();
    let public = store.import(name, &pem)?;
    println!("Added public keys '{name}' ({})", describe(public.level));
    println!("  Signing id: {}", public.sign_id()?);
    println!("  Check this id with the owner over a channel you trust before relying on it.");
    Ok(())
}

fn boot_status() -> Result<()> {
    println!("Boot status");
    println!("{}", "=".repeat(50));
    #[cfg(target_os = "linux")]
    {
        if Path::new("/sys/firmware/efi").exists() {
            println!("  Firmware:    UEFI");
            let variable = Path::new(
                "/sys/firmware/efi/efivars/SecureBoot-8be4df61-93ca-11d2-aa0d-00e098032b8c",
            );
            let state = match std::fs::read(variable) {
                Ok(data) if data.last() == Some(&1) => "on",
                Ok(_) => "off",
                Err(_) => "unknown (the firmware variable could not be read)",
            };
            println!("  Secure Boot: {state}");
        } else {
            println!("  Firmware:    BIOS, or UEFI started in legacy mode");
            println!("  Secure Boot: not possible in this mode");
        }
    }
    #[cfg(not(target_os = "linux"))]
    println!("  This check needs Linux.");
    println!();
    println!("Zernel does not support Secure Boot yet, and this command verifies nothing.");
    println!("No part of the boot chain uses post-quantum signatures.");
    Ok(())
}

/// Sign the saved models that have no signature, or take this key's
/// signatures away again.
fn sign_models(key: &str, remove: bool) -> Result<()> {
    let models = dirs::home_dir()
        .ok_or_else(|| anyhow!("your home folder could not be found"))?
        .join(".zernel")
        .join("models");
    let done = readiness::sign_models(&store(), key, remove, &models)?;
    for line in &done.lines {
        println!("{line}");
    }
    if remove {
        println!("Signatures removed: {}", done.changed);
    } else {
        println!("Models signed with key '{key}': {}", done.changed);
        if done.changed > 0 {
            println!("To check one: zernel pqc verify ~/.zernel/models/<name>/<tag>");
        }
    }
    Ok(())
}

pub async fn run(cmd: PqcCommands) -> Result<()> {
    match cmd {
        PqcCommands::Status => status(),
        PqcCommands::Keygen { name, level, force } => keygen(&name, level, force),
        PqcCommands::Sign { path, key } => sign_path(&path, &key),
        PqcCommands::Verify { path, public } => verify_path(&path, public),
        PqcCommands::Encrypt {
            path,
            key,
            public,
            remove,
        } => encrypt_path(&path, &key, public, remove),
        PqcCommands::Decrypt {
            path,
            key,
            output,
            remove,
        } => decrypt_path(&path, &key, output, remove),
        PqcCommands::Keys => list_keys(),
        PqcCommands::Import { file, name } => import(&file, &name),
        PqcCommands::BootStatus => boot_status(),
        PqcCommands::Scan { json } => readiness::report(true, json).await,
        PqcCommands::Report { json } => readiness::report(false, json).await,
        PqcCommands::Inventory { json } => readiness::inventory(json).await,
        PqcCommands::Fixes { json } => readiness::fixes(json).await,
        PqcCommands::Fix { id, yes } => readiness::apply(&id, yes).await,
        PqcCommands::Revert { id } => readiness::revert(&id).await,
        PqcCommands::History { limit, json } => readiness::history(limit, json).await,
        PqcCommands::SignModels { key, remove } => sign_models(&key, remove),
    }
}
