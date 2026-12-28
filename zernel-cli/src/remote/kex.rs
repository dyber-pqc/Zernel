// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! What a key exchange of SSH is, in words.
//!
//! The name is the one `ssh -v` prints ("kex: algorithm: ..."). Only the
//! exchange is judged here: whether the session keys of a connection would
//! hold against a quantum computer that records the traffic today. The host
//! key and the user's key are another matter: OpenSSH has no post-quantum
//! signatures yet, and nothing here claims any.

use serde::Serialize;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Kind {
    /// ML-KEM (FIPS 203) together with a classical exchange.
    MlKem,
    /// Streamlined NTRU Prime together with X25519. Post-quantum, but not
    /// a NIST standard.
    NtruPrime,
    /// Nothing that holds against a quantum computer.
    Classical,
}

/// The kind of an exchange, by the name ssh gives it.
pub fn kind(name: &str) -> Kind {
    let name = name.trim().to_ascii_lowercase();
    if name.starts_with("mlkem") {
        Kind::MlKem
    } else if name.starts_with("sntrup") {
        Kind::NtruPrime
    } else {
        Kind::Classical
    }
}

pub fn post_quantum(name: &str) -> bool {
    kind(name) != Kind::Classical
}

/// The exchange in words, for a person.
pub fn describe(name: &str) -> String {
    let lower = name.trim().to_ascii_lowercase();
    match kind(name) {
        Kind::MlKem if lower.starts_with("mlkem768x25519") => {
            "ML-KEM-768 with X25519, post-quantum".to_string()
        }
        Kind::MlKem => format!("{name}, ML-KEM, post-quantum"),
        Kind::NtruPrime => {
            "Streamlined NTRU Prime with X25519, post-quantum (not a NIST standard)".to_string()
        }
        Kind::Classical => format!("{name}, not post-quantum"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exchanges_are_told_apart_by_their_names() {
        assert_eq!(kind("mlkem768x25519-sha256"), Kind::MlKem);
        assert_eq!(kind("sntrup761x25519-sha512@openssh.com"), Kind::NtruPrime);
        assert_eq!(kind("sntrup761x25519-sha512"), Kind::NtruPrime);
        assert_eq!(kind("curve25519-sha256"), Kind::Classical);
        assert_eq!(kind("diffie-hellman-group14-sha256"), Kind::Classical);
        assert!(post_quantum("mlkem768x25519-sha256"));
        assert!(!post_quantum("ecdh-sha2-nistp256"));
        assert_eq!(
            describe("mlkem768x25519-sha256"),
            "ML-KEM-768 with X25519, post-quantum"
        );
        assert_eq!(
            describe("curve25519-sha256"),
            "curve25519-sha256, not post-quantum"
        );
    }
}
