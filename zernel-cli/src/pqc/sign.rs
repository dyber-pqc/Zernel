// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! Signing a file or a folder with ML-DSA, and checking that signature.
//!
//! What is signed is a manifest: a small JSON text that lists every file
//! with its size and hash. The ML-DSA signature covers the bytes of the
//! manifest exactly as stored. `PATH.zernel-sig` holds both:
//!
//! ```json
//! { "format": "zernel-signature", "version": 2, "algorithm": "ML-DSA-65",
//!   "key_id": "<SHA-256 of the signer's public key>",
//!   "manifest": "<base64>", "signature": "<base64>" }
//! ```
//!
//! Paths in the manifest are relative to what was signed, so the result
//! does not depend on where the folder is or how its path was typed.
//!
//! A manifest can carry an `origin`: a statement of where the content
//! came from, such as the training run of a model. It is signed with the
//! rest, so it cannot be changed afterwards. It is what the signer says,
//! and a signature does not make it true.
//!
//! Checking needs only the signer's public key. It can be done without
//! Zernel: decode the two base64 fields into files and run
//! `openssl pkeyutl -verify -pubin -inkey NAME.pub.pem -in manifest
//! -sigfile signature`, then compare the hashes in the manifest with
//! `sha256sum`.

use super::keys::{Level, PrivateKeys, PublicKeys, LEVELS};
use super::ossl::{self, Hash};
use anyhow::{anyhow, bail, Context, Result};
use base64::Engine;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

const B64: base64::engine::GeneralPurpose = base64::engine::general_purpose::STANDARD;

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub path: String,
    pub size: u64,
    pub hash: String,
}

#[derive(Serialize, Deserialize, Debug)]
pub struct Manifest {
    #[serde(rename = "type")]
    pub kind: String,
    pub version: u32,
    pub hash: String,
    /// "file" or "directory".
    pub root: String,
    pub signed_at: String,
    pub entries: Vec<Entry>,
    /// Where the content came from, as the signer states it. Left out for
    /// a plain file or folder. Readers from before it existed skip it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<serde_json::Value>,
}

#[derive(Serialize, Deserialize)]
pub struct SignatureFile {
    pub format: String,
    pub version: u32,
    pub algorithm: String,
    pub key_id: String,
    pub manifest: String,
    pub signature: String,
}

/// What a valid signature tells the caller.
#[derive(Debug)]
pub struct Verified {
    pub key_id: String,
    pub algorithm: String,
    pub signed_at: String,
    pub files: usize,
    /// The signer's statement of where the content came from, if any.
    pub origin: Option<serde_json::Value>,
}

/// What a check found when the signature itself is valid.
#[derive(Debug)]
pub enum Outcome {
    /// The content is what was signed.
    Same(Verified),
    /// The signature is valid, and the content is not what was signed.
    Different {
        signed: Verified,
        problems: Vec<String>,
    },
}

/// Where the signature of `path` is kept.
pub fn signature_path(path: &Path) -> PathBuf {
    let mut name = path
        .components()
        .next_back()
        .map(|c| c.as_os_str().to_os_string())
        .unwrap_or_default();
    name.push(".zernel-sig");
    match path.parent() {
        Some(parent) if !name.is_empty() => parent.join(name),
        _ => PathBuf::from(name),
    }
}

fn hash_file(path: &Path, hash: Hash) -> Result<(u64, String)> {
    let mut file =
        std::fs::File::open(path).with_context(|| format!("could not read {}", path.display()))?;
    let mut digest = ossl::Digest::new(hash)?;
    let mut buffer = vec![0u8; 1 << 20];
    let mut size = 0u64;
    loop {
        let read = file
            .read(&mut buffer)
            .with_context(|| format!("could not read {}", path.display()))?;
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read])?;
        size += read as u64;
    }
    Ok((size, ossl::hex(&digest.finish()?)))
}

fn walk(root: &Path, dir: &Path, hash: Hash, entries: &mut Vec<Entry>) -> Result<()> {
    let mut children: Vec<PathBuf> = std::fs::read_dir(dir)
        .with_context(|| format!("could not list {}", dir.display()))?
        .collect::<std::io::Result<Vec<_>>>()?
        .into_iter()
        .map(|entry| entry.path())
        .collect();
    children.sort();
    for child in children {
        let link = std::fs::symlink_metadata(&child)?;
        // A link to a file counts as that file: its content is what a
        // program loading the model would read. A link to a folder is
        // refused, because it can lead anywhere, including back here.
        let target = std::fs::metadata(&child)
            .with_context(|| format!("broken link {}", child.display()))?;
        if target.is_dir() {
            if link.file_type().is_symlink() {
                bail!(
                    "{} is a link to a folder, which cannot be signed",
                    child.display()
                );
            }
            walk(root, &child, hash, entries)?;
        } else if target.is_file() {
            let relative = child.strip_prefix(root).unwrap_or(&child);
            let mut parts = Vec::new();
            for part in relative.components() {
                let part = part.as_os_str().to_str().ok_or_else(|| {
                    anyhow!("{} has a name that is not valid UTF-8", child.display())
                })?;
                parts.push(part);
            }
            let (size, digest) = hash_file(&child, hash)?;
            entries.push(Entry {
                path: parts.join("/"),
                size,
                hash: digest,
            });
        } else {
            bail!("{} is neither a file nor a folder", child.display());
        }
    }
    Ok(())
}

/// Hash `path`: one entry for a file, one per file for a folder, sorted.
pub fn entries_of(path: &Path, hash: Hash) -> Result<(String, Vec<Entry>)> {
    let meta = std::fs::metadata(path).with_context(|| format!("not found: {}", path.display()))?;
    if meta.is_file() {
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| anyhow!("{} has a name that is not valid UTF-8", path.display()))?;
        let (size, digest) = hash_file(path, hash)?;
        return Ok((
            "file".into(),
            vec![Entry {
                path: name.to_string(),
                size,
                hash: digest,
            }],
        ));
    }
    if !meta.is_dir() {
        bail!("{} is neither a file nor a folder", path.display());
    }
    let mut entries = Vec::new();
    walk(path, path, hash, &mut entries)?;
    entries.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(("directory".into(), entries))
}

/// What a file or folder holds, hashed: the part of a manifest that does
/// not depend on when or by whom it is signed.
pub struct Content {
    hash: Hash,
    root: String,
    entries: Vec<Entry>,
}

impl Content {
    pub fn read(path: &Path, hash: Hash) -> Result<Content> {
        let (root, entries) = entries_of(path, hash)?;
        Ok(Content {
            hash,
            root,
            entries,
        })
    }

    /// One hash for all of it. The same files under the same names give
    /// the same digest, whatever folder they are in.
    pub fn digest(&self) -> Result<String> {
        let bytes = serde_json::to_vec(&serde_json::json!({
            "hash": self.hash.name(),
            "root": self.root,
            "entries": self.entries,
        }))?;
        Ok(ossl::hex(&ossl::hash(Hash::Sha256, &bytes)?))
    }
}

/// Sign `path` and write `PATH.zernel-sig`. Returns the signature file's
/// path and the number of files covered.
pub fn sign(path: &Path, keys: &PrivateKeys) -> Result<(PathBuf, usize)> {
    sign_with(path, keys, None)
}

/// As `sign`, with a statement of where the content came from inside
/// what is signed.
pub fn sign_with(
    path: &Path,
    keys: &PrivateKeys,
    origin: Option<serde_json::Value>,
) -> Result<(PathBuf, usize)> {
    sign_content(path, keys, origin, None)
}

/// As `sign_with`, for a caller that has hashed the content already, so
/// that a large model is not read twice. Content hashed with another
/// hash than the key's level uses is read again.
pub fn sign_content(
    path: &Path,
    keys: &PrivateKeys,
    origin: Option<serde_json::Value>,
    content: Option<Content>,
) -> Result<(PathBuf, usize)> {
    let Content { root, entries, .. } = match content {
        Some(content) if content.hash == keys.level.hash => content,
        _ => Content::read(path, keys.level.hash)?,
    };
    let count = entries.len();
    let manifest = Manifest {
        kind: "zernel-manifest".into(),
        version: 1,
        hash: keys.level.hash.name().into(),
        root,
        signed_at: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
        entries,
        origin,
    };
    let manifest_bytes = serde_json::to_vec(&manifest)?;
    let signature = ossl::sign(&keys.sign, &manifest_bytes)?;
    let file = SignatureFile {
        format: "zernel-signature".into(),
        version: 2,
        algorithm: keys.level.signature.into(),
        key_id: keys.public()?.sign_id()?,
        manifest: B64.encode(&manifest_bytes),
        signature: B64.encode(&signature),
    };
    let out = signature_path(path);
    std::fs::write(&out, serde_json::to_string_pretty(&file)?)
        .with_context(|| format!("could not write {}", out.display()))?;
    Ok((out, count))
}

/// The key id a signature file names, so the caller can find the key.
pub fn signer_of(path: &Path) -> Result<String> {
    Ok(read_signature(path)?.key_id)
}

/// The key id and the algorithm the signature of `path` names. Nothing
/// is checked: this only reads what the file says about itself.
pub fn named_in(path: &Path) -> Result<(String, String)> {
    let file = read_signature(path)?;
    Ok((file.key_id, file.algorithm))
}

fn read_signature(path: &Path) -> Result<SignatureFile> {
    let sig_path = signature_path(path);
    let text = std::fs::read_to_string(&sig_path).map_err(|_| {
        anyhow!(
            "{} is not signed: there is no {}",
            path.display(),
            sig_path.display()
        )
    })?;
    let json: serde_json::Value = serde_json::from_str(&text)
        .with_context(|| format!("{} is not a signature file", sig_path.display()))?;
    if json.get("file_hash").is_some() && json.get("format").is_none() {
        bail!(
            "{} is from zernel 0.1.0. It is a keyed checksum, not a signature, and proves nothing about who made it. Sign again: zernel pqc sign {}",
            sig_path.display(),
            path.display()
        );
    }
    let file: SignatureFile = serde_json::from_value(json)
        .with_context(|| format!("{} is not a signature file", sig_path.display()))?;
    if file.format != "zernel-signature" || file.version != 2 {
        bail!(
            "{} has a format this version does not know",
            sig_path.display()
        );
    }
    Ok(file)
}

fn level_for(algorithm: &str) -> Option<Level> {
    LEVELS
        .into_iter()
        .find(|level| level.signature == algorithm)
}

/// Check the signature of `path` against `signer`, the public keys the
/// caller trusts. Every way of failing is an error: no signature, another
/// signer, a signature that does not verify, a changed, missing or added
/// file.
pub fn verify(path: &Path, signer: &PublicKeys) -> Result<Verified> {
    match check(path, signer)? {
        Outcome::Same(verified) => Ok(verified),
        Outcome::Different { problems, .. } => {
            let shown: Vec<&str> = problems.iter().take(10).map(String::as_str).collect();
            let more = if problems.len() > shown.len() {
                format!(" (and {} more)", problems.len() - shown.len())
            } else {
                String::new()
            };
            bail!(
                "the signature is valid, but the content is NOT what was signed: {}{more}",
                shown.join("; ")
            )
        }
    }
}

/// As `verify`, for a caller that wants to tell a valid signature over
/// changed content from every other failure. An error still means that
/// the signature itself could not be relied on.
pub fn check(path: &Path, signer: &PublicKeys) -> Result<Outcome> {
    let file = read_signature(path)?;
    let level = level_for(&file.algorithm).ok_or_else(|| {
        anyhow!(
            "the signature uses {}, which this version does not know",
            file.algorithm
        )
    })?;
    let signer_id = signer.sign_id()?;
    if file.key_id != signer_id || level != signer.level {
        bail!(
            "signed by another key ({}), not by the one given ({})",
            super::keys::short(&file.key_id),
            super::keys::short(&signer_id)
        );
    }
    let manifest_bytes = B64
        .decode(&file.manifest)
        .map_err(|_| anyhow!("the signature file is damaged"))?;
    let signature = B64
        .decode(&file.signature)
        .map_err(|_| anyhow!("the signature file is damaged"))?;
    if !ossl::verify(&signer.sign, &manifest_bytes, &signature)? {
        bail!("the signature is NOT valid: the signature file was altered or was not made with this key");
    }

    // Only now is the manifest trusted.
    let manifest: Manifest =
        serde_json::from_slice(&manifest_bytes).context("the signed manifest is not readable")?;
    if manifest.kind != "zernel-manifest" || manifest.version != 1 {
        bail!("the signed manifest has a format this version does not know");
    }
    let hash = Hash::from_name(&manifest.hash).ok_or_else(|| {
        anyhow!(
            "the signed manifest uses an unknown hash, {}",
            manifest.hash
        )
    })?;
    let (root, current) = entries_of(path, hash)?;
    let mut problems = Vec::new();
    if root != manifest.root {
        problems.push(format!(
            "a {} was signed, and this is a {root}",
            manifest.root
        ));
    }
    let listed: BTreeMap<&str, &Entry> = manifest
        .entries
        .iter()
        .map(|e| (e.path.as_str(), e))
        .collect();
    let present: BTreeMap<&str, &Entry> = current.iter().map(|e| (e.path.as_str(), e)).collect();
    for (name, entry) in &listed {
        match present.get(name) {
            None => problems.push(format!("missing: {name}")),
            Some(now)
                if now.size != entry.size
                    || !ossl::same_bytes(now.hash.as_bytes(), entry.hash.as_bytes()) =>
            {
                problems.push(format!("changed: {name}"))
            }
            Some(_) => {}
        }
    }
    for name in present.keys() {
        if !listed.contains_key(name) {
            problems.push(format!("added after signing: {name}"));
        }
    }
    let signed = Verified {
        key_id: file.key_id,
        algorithm: file.algorithm,
        signed_at: manifest.signed_at.clone(),
        files: manifest.entries.len(),
        origin: manifest.origin.clone(),
    };
    if problems.is_empty() {
        Ok(Outcome::Same(signed))
    } else {
        Ok(Outcome::Different { signed, problems })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pqc::keys::{LEVEL_3, LEVEL_5};

    fn write(path: &Path, data: &[u8]) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, data).unwrap();
    }

    fn model_dir(root: &Path) -> PathBuf {
        let dir = root.join("llama");
        write(&dir.join("config.json"), b"{\"layers\": 80}");
        write(&dir.join("weights/part-0.bin"), &[1u8; 5000]);
        write(&dir.join("weights/part-1.bin"), &[2u8; 3]);
        write(&dir.join("empty.txt"), b"");
        dir
    }

    #[test]
    fn signature_path_ignores_how_the_path_was_typed() {
        assert_eq!(
            signature_path(Path::new("m.bin")),
            PathBuf::from("m.bin.zernel-sig")
        );
        assert_eq!(
            signature_path(Path::new("a/b/model/")),
            PathBuf::from("a/b/model.zernel-sig")
        );
        assert_eq!(
            signature_path(Path::new("./model")),
            PathBuf::from("./model.zernel-sig")
        );
    }

    #[test]
    fn entries_are_relative_sorted_and_complete() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = model_dir(tmp.path());
        let (root, entries) = entries_of(&dir, Hash::Sha256).unwrap();
        assert_eq!(root, "directory");
        let paths: Vec<&str> = entries.iter().map(|e| e.path.as_str()).collect();
        assert_eq!(
            paths,
            [
                "config.json",
                "empty.txt",
                "weights/part-0.bin",
                "weights/part-1.bin"
            ]
        );
        assert_eq!(entries[1].size, 0);
        assert_eq!(
            entries[1].hash,
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(entries[2].size, 5000);

        // The same folder reached by another spelling of its path.
        let other = dir.join("weights").join("..");
        assert_eq!(entries_of(&other, Hash::Sha256).unwrap().1, entries);
    }

    #[test]
    fn a_signed_file_verifies_and_any_change_is_caught() {
        if !ossl::post_quantum_available() {
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let file = tmp.path().join("model.bin");
        write(&file, b"weights");
        for level in [LEVEL_3, LEVEL_5] {
            let keys = PrivateKeys::generate(level).unwrap();
            let public = keys.public().unwrap();
            let (sig_path, count) = sign(&file, &keys).unwrap();
            assert_eq!(count, 1);
            assert_eq!(sig_path, tmp.path().join("model.bin.zernel-sig"));

            let verified = verify(&file, &public).unwrap();
            assert_eq!(verified.algorithm, level.signature);
            assert_eq!(verified.key_id, public.sign_id().unwrap());
            assert_eq!(signer_of(&file).unwrap(), public.sign_id().unwrap());

            // Another key.
            let stranger = PrivateKeys::generate(level).unwrap().public().unwrap();
            assert!(verify(&file, &stranger)
                .unwrap_err()
                .to_string()
                .contains("another key"));

            // A changed file.
            write(&file, b"weightz");
            assert!(verify(&file, &public)
                .unwrap_err()
                .to_string()
                .contains("changed: model.bin"));
            write(&file, b"weights");
            verify(&file, &public).unwrap();
        }
    }

    #[test]
    fn a_signed_folder_catches_changed_missing_and_added_files() {
        if !ossl::post_quantum_available() {
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let dir = model_dir(tmp.path());
        let keys = PrivateKeys::generate(LEVEL_3).unwrap();
        let public = keys.public().unwrap();
        let (sig_path, count) = sign(&dir, &keys).unwrap();
        assert_eq!(count, 4);
        assert_eq!(sig_path, tmp.path().join("llama.zernel-sig"));
        assert_eq!(verify(&dir, &public).unwrap().files, 4);

        // Signed once, checked under any spelling of the path.
        verify(&dir.join("weights").join(".."), &public).unwrap_err(); // the signature file is looked for beside that spelling
        let moved = tmp.path().join("elsewhere");
        std::fs::rename(&dir, &moved).unwrap();
        std::fs::rename(&sig_path, tmp.path().join("elsewhere.zernel-sig")).unwrap();
        assert_eq!(verify(&moved, &public).unwrap().files, 4);

        write(&moved.join("weights/part-1.bin"), &[2u8, 2, 3]);
        let error = verify(&moved, &public).unwrap_err().to_string();
        assert!(error.contains("changed: weights/part-1.bin"), "{error}");
        write(&moved.join("weights/part-1.bin"), &[2u8; 3]);

        std::fs::remove_file(moved.join("config.json")).unwrap();
        write(&moved.join("payload.pkl"), b"evil");
        let error = verify(&moved, &public).unwrap_err().to_string();
        assert!(error.contains("missing: config.json"), "{error}");
        assert!(
            error.contains("added after signing: payload.pkl"),
            "{error}"
        );
    }

    #[test]
    fn an_edited_signature_file_is_refused() {
        if !ossl::post_quantum_available() {
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let file = tmp.path().join("model.bin");
        write(&file, b"weights");
        let keys = PrivateKeys::generate(LEVEL_3).unwrap();
        let public = keys.public().unwrap();
        let (sig_path, _) = sign(&file, &keys).unwrap();
        let original = std::fs::read_to_string(&sig_path).unwrap();
        let parsed: SignatureFile = serde_json::from_str(&original).unwrap();

        // A manifest rewritten to match a changed file, with the old signature.
        write(&file, b"weightz");
        let mut manifest: Manifest =
            serde_json::from_slice(&B64.decode(&parsed.manifest).unwrap()).unwrap();
        manifest.entries = entries_of(&file, Hash::Sha256).unwrap().1;
        let forged = SignatureFile {
            manifest: B64.encode(serde_json::to_vec(&manifest).unwrap()),
            ..parsed
        };
        std::fs::write(&sig_path, serde_json::to_string(&forged).unwrap()).unwrap();
        let error = verify(&file, &public).unwrap_err().to_string();
        assert!(error.contains("NOT valid"), "{error}");

        // Not a signature file at all, and no signature file.
        std::fs::write(&sig_path, "{}").unwrap();
        assert!(verify(&file, &public).is_err());
        std::fs::remove_file(&sig_path).unwrap();
        assert!(verify(&file, &public)
            .unwrap_err()
            .to_string()
            .contains("is not signed"));
    }

    #[test]
    fn an_origin_is_signed_with_the_files() {
        if !ossl::post_quantum_available() {
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let dir = model_dir(tmp.path());
        let keys = PrivateKeys::generate(LEVEL_3).unwrap();
        let public = keys.public().unwrap();
        let origin = serde_json::json!({"run": {"id": "exp-1", "metrics": {"loss": 0.25}}});
        let (sig_path, _) = sign_with(&dir, &keys, Some(origin.clone())).unwrap();
        assert_eq!(verify(&dir, &public).unwrap().origin, Some(origin.clone()));

        // Changed content: the origin that was signed is still reported.
        write(&dir.join("config.json"), b"{}");
        match check(&dir, &public).unwrap() {
            Outcome::Different { signed, problems } => {
                assert_eq!(signed.origin, Some(origin));
                assert_eq!(problems, ["changed: config.json"]);
            }
            Outcome::Same(_) => panic!("a changed file was not noticed"),
        }
        write(&dir.join("config.json"), b"{\"layers\": 80}");
        verify(&dir, &public).unwrap();

        // Another origin written into the signature file is not accepted.
        let parsed: SignatureFile =
            serde_json::from_str(&std::fs::read_to_string(&sig_path).unwrap()).unwrap();
        let mut manifest: Manifest =
            serde_json::from_slice(&B64.decode(&parsed.manifest).unwrap()).unwrap();
        manifest.origin = Some(serde_json::json!({"run": {"id": "exp-2"}}));
        let forged = SignatureFile {
            manifest: B64.encode(serde_json::to_vec(&manifest).unwrap()),
            ..parsed
        };
        std::fs::write(&sig_path, serde_json::to_string(&forged).unwrap()).unwrap();
        let error = check(&dir, &public).unwrap_err().to_string();
        assert!(error.contains("NOT valid"), "{error}");
    }

    #[test]
    fn content_has_one_digest_wherever_it_is() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = model_dir(tmp.path());
        let digest = Content::read(&dir, Hash::Sha256).unwrap().digest().unwrap();
        assert_eq!(digest.len(), 64);
        let moved = tmp.path().join("elsewhere");
        std::fs::rename(&dir, &moved).unwrap();
        assert_eq!(
            Content::read(&moved, Hash::Sha256)
                .unwrap()
                .digest()
                .unwrap(),
            digest
        );
        write(&moved.join("weights/part-1.bin"), &[2u8, 2, 3]);
        assert_ne!(
            Content::read(&moved, Hash::Sha256)
                .unwrap()
                .digest()
                .unwrap(),
            digest
        );
    }

    #[test]
    fn content_hashed_before_is_signed_without_reading_again() {
        if !ossl::post_quantum_available() {
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let dir = model_dir(tmp.path());
        for level in [LEVEL_3, LEVEL_5] {
            let keys = PrivateKeys::generate(level).unwrap();
            // Hashed with SHA-256: what level 3 uses, and not level 5.
            let content = Content::read(&dir, Hash::Sha256).unwrap();
            let (_, files) = sign_content(&dir, &keys, None, Some(content)).unwrap();
            assert_eq!(files, 4);
            verify(&dir, &keys.public().unwrap()).unwrap();
        }
    }

    #[test]
    fn a_signature_without_an_origin_reads_as_before() {
        if !ossl::post_quantum_available() {
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let file = tmp.path().join("model.bin");
        write(&file, b"weights");
        let keys = PrivateKeys::generate(LEVEL_3).unwrap();
        let (sig_path, _) = sign(&file, &keys).unwrap();
        let parsed: SignatureFile =
            serde_json::from_str(&std::fs::read_to_string(sig_path).unwrap()).unwrap();
        let manifest = String::from_utf8(B64.decode(&parsed.manifest).unwrap()).unwrap();
        assert!(!manifest.contains("origin"), "{manifest}");
        assert!(verify(&file, &keys.public().unwrap())
            .unwrap()
            .origin
            .is_none());
    }

    #[test]
    fn a_checksum_file_from_0_1_0_is_named_for_what_it_is() {
        if !ossl::post_quantum_available() {
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let file = tmp.path().join("model.bin");
        write(&file, b"weights");
        std::fs::write(
            tmp.path().join("model.bin.zernel-sig"),
            r#"{"version":"1.0","algorithm":"ML-DSA-65+ML-KEM-768 (SHA256-HMAC+AES256-GCM hybrid)","key_id":"ab","signed_at":"x","file_hash":"cd","signature":"ef"}"#,
        )
        .unwrap();
        let public = PrivateKeys::generate(LEVEL_3).unwrap().public().unwrap();
        let error = verify(&file, &public).unwrap_err().to_string();
        assert!(error.contains("not a signature"), "{error}");
    }

    /// The claim in the module description: a signature can be checked,
    /// and made, with the plain `openssl` command.
    #[test]
    fn signatures_interoperate_with_the_openssl_command() {
        if !ossl::post_quantum_available() {
            return;
        }
        let run = |args: &[&str]| std::process::Command::new("openssl").args(args).output();
        if run(&["version"]).is_err() {
            eprintln!("skipped: no openssl command");
            return;
        }
        let tmp = tempfile::tempdir().unwrap();
        let p = |name: &str| tmp.path().join(name).to_string_lossy().to_string();
        let file = tmp.path().join("model.bin");
        write(&file, b"weights");
        let keys = PrivateKeys::generate(LEVEL_3).unwrap();
        std::fs::write(p("private.pem"), keys.to_pem().unwrap()).unwrap();
        std::fs::write(p("public.pem"), keys.public_pem().unwrap()).unwrap();

        // Zernel signs, openssl verifies.
        let (sig_path, _) = sign(&file, &keys).unwrap();
        let parsed: SignatureFile =
            serde_json::from_str(&std::fs::read_to_string(sig_path).unwrap()).unwrap();
        std::fs::write(p("manifest"), B64.decode(&parsed.manifest).unwrap()).unwrap();
        std::fs::write(p("signature"), B64.decode(&parsed.signature).unwrap()).unwrap();
        let verify_args = |manifest: &str| {
            let (public, signature) = (p("public.pem"), p("signature"));
            run(&[
                "pkeyutl", "-verify", "-pubin", "-inkey", &public, "-in", manifest, "-sigfile",
                &signature,
            ])
            .unwrap()
        };
        let ok = verify_args(&p("manifest"));
        assert!(
            ok.status.success(),
            "{}",
            String::from_utf8_lossy(&ok.stderr)
        );
        std::fs::write(p("other"), b"another manifest").unwrap();
        assert!(!verify_args(&p("other")).status.success());

        // openssl signs with the same private key file, Zernel verifies.
        let made = run(&[
            "pkeyutl",
            "-sign",
            "-inkey",
            &p("private.pem"),
            "-in",
            &p("manifest"),
            "-out",
            &p("theirs"),
        ])
        .unwrap();
        assert!(
            made.status.success(),
            "{}",
            String::from_utf8_lossy(&made.stderr)
        );
        let theirs = std::fs::read(p("theirs")).unwrap();
        let manifest = B64.decode(&parsed.manifest).unwrap();
        assert!(ossl::verify(&keys.public().unwrap().sign, &manifest, &theirs).unwrap());
    }
}
