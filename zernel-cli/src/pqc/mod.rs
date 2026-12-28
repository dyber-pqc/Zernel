// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! Post-quantum signatures and encryption for files: what `zernel pqc`
//! is made of.
//!
//! - `ossl`: every cryptographic operation, done by the system's OpenSSL
//! - `keys`: key pairs and the key store
//! - `sign`: ML-DSA signatures over a manifest of files
//! - `seal`: file encryption to a public key, ML-KEM together with X25519
//! - `readiness`: the command line of the readiness daemon `zernel-pqcd`
//!
//! `docs/pqc-audit.md` records what this replaced and why.

pub mod keys;
pub mod ossl;
pub mod readiness;
pub mod seal;
pub mod sign;
