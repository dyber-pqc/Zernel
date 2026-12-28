// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! Reading OpenSSH public keys: which algorithm, how many bits.
//!
//! A public key line is `TYPE BASE64 [COMMENT]`, in `*.pub` files, and
//! with options in front in `authorized_keys`. The size of an RSA key is
//! not in the type name: it is the length of the modulus inside the
//! base64 part (RFC 4253, section 6.6).

use base64::Engine;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicKey {
    /// "RSA", "DSA", "ECDSA", "Ed25519".
    pub algorithm: String,
    pub bits: Option<u32>,
    /// The key type as OpenSSH writes it, for example "ssh-ed25519".
    pub key_type: String,
    pub comment: String,
}

fn algorithm_of(key_type: &str) -> Option<(&'static str, Option<u32>)> {
    // "sk-" keys live on a security token and use the same algorithms.
    let base = key_type.strip_prefix("sk-").unwrap_or(key_type);
    let base = base.strip_suffix("@openssh.com").unwrap_or(base);
    match base {
        "ssh-rsa" => Some(("RSA", None)),
        "ssh-dss" => Some(("DSA", Some(1024))),
        "ssh-ed25519" => Some(("Ed25519", None)),
        "ecdsa-sha2-nistp256" => Some(("ECDSA", Some(256))),
        "ecdsa-sha2-nistp384" => Some(("ECDSA", Some(384))),
        "ecdsa-sha2-nistp521" => Some(("ECDSA", Some(521))),
        _ => None,
    }
}

/// The bit length of the modulus in an `ssh-rsa` key blob: three
/// length-prefixed fields, the type name, the exponent and the modulus.
fn rsa_bits(blob: &[u8]) -> Option<u32> {
    let mut rest = blob;
    let field = |rest: &mut &[u8]| -> Option<Vec<u8>> {
        let length = u32::from_be_bytes(rest.get(..4)?.try_into().ok()?) as usize;
        let value = rest.get(4..4 + length)?.to_vec();
        *rest = &rest[4 + length..];
        Some(value)
    };
    let name = field(&mut rest)?;
    if name != b"ssh-rsa" {
        return None;
    }
    let _exponent = field(&mut rest)?;
    let modulus = field(&mut rest)?;
    let significant: Vec<u8> = modulus.into_iter().skip_while(|byte| *byte == 0).collect();
    let first = *significant.first()?;
    Some((significant.len() as u32 - 1) * 8 + (8 - first.leading_zeros()))
}

/// Parse one line. None for blank lines, comments, and anything that is
/// not a public key this code knows.
pub fn parse_line(line: &str) -> Option<PublicKey> {
    let line = line.trim();
    if line.is_empty() || line.starts_with('#') {
        return None;
    }
    let fields: Vec<&str> = line.split_whitespace().collect();
    // In authorized_keys the key type may come after options.
    let start = fields
        .iter()
        .position(|field| algorithm_of(field).is_some())?;
    let key_type = fields[start];
    let (algorithm, mut bits) = algorithm_of(key_type)?;
    let encoded = fields.get(start + 1)?;
    let blob = base64::engine::general_purpose::STANDARD
        .decode(encoded)
        .ok()?;
    if algorithm == "RSA" {
        bits = rsa_bits(&blob);
        bits?;
    }
    Some(PublicKey {
        algorithm: algorithm.to_string(),
        bits,
        key_type: key_type.to_string(),
        comment: fields[start + 2..].join(" "),
    })
}

/// For tests here and in the scans: an ssh-rsa key line with a modulus of
/// `bits` bits.
#[cfg(test)]
pub fn rsa_line(bits: u32) -> String {
    let mut blob = Vec::new();
    let mut put = |bytes: &[u8]| {
        blob.extend_from_slice(&(bytes.len() as u32).to_be_bytes());
        blob.extend_from_slice(bytes);
    };
    put(b"ssh-rsa");
    put(&[1, 0, 1]);
    // As OpenSSH writes it: a zero byte in front when the top bit is set.
    let mut modulus = vec![0u8];
    modulus.extend(vec![0xffu8; (bits / 8) as usize]);
    put(&modulus);
    format!(
        "ssh-rsa {} test@host",
        base64::engine::general_purpose::STANDARD.encode(&blob)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rsa_size_comes_from_the_modulus() {
        for bits in [1024, 2048, 3072, 4096] {
            let key = parse_line(&rsa_line(bits)).unwrap();
            assert_eq!((key.algorithm.as_str(), key.bits), ("RSA", Some(bits)));
            assert_eq!(key.comment, "test@host");
        }
    }

    #[test]
    fn a_real_ed25519_key_is_read() {
        // The shape of what ssh-keygen -t ed25519 writes.
        let key = parse_line("ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl user@example").unwrap();
        assert_eq!(
            (key.algorithm.as_str(), key.bits, key.key_type.as_str()),
            ("Ed25519", None, "ssh-ed25519")
        );
    }

    #[test]
    fn other_types_options_and_junk() {
        let blob = base64::engine::general_purpose::STANDARD.encode(b"anything");
        let ecdsa = parse_line(&format!("ecdsa-sha2-nistp384 {blob}")).unwrap();
        assert_eq!((ecdsa.algorithm.as_str(), ecdsa.bits), ("ECDSA", Some(384)));
        let token = parse_line(&format!("sk-ssh-ed25519@openssh.com {blob} yubikey")).unwrap();
        assert_eq!(token.algorithm, "Ed25519");
        let dsa = parse_line(&format!("ssh-dss {blob}")).unwrap();
        assert_eq!(dsa.algorithm, "DSA");

        // authorized_keys: options first.
        let line = format!(
            "command=\"/bin/true\",no-pty {} backup",
            rsa_line(2048).trim_end_matches(" test@host")
        );
        let key = parse_line(&line).unwrap();
        assert_eq!((key.bits, key.comment.as_str()), (Some(2048), "backup"));

        for junk in [
            "",
            "# comment",
            "hello world",
            "ssh-rsa not-base64!",
            "ssh-rsa AAAA",
        ] {
            assert!(parse_line(junk).is_none(), "{junk}");
        }
    }
}
