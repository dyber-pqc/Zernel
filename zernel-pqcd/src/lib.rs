// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! Zernel post-quantum readiness: what the daemon `zernel-pqcd` does.
//!
//! - `scan` looks at this machine's cryptography and reports where it
//!   stands. It changes nothing.
//! - `fix` holds the changes Zernel can make, each with a way back.
//! - `store` keeps scans and the record of every change.
//! - `client` is how other programs ask the daemon over D-Bus.
//!
//! Nothing here does cryptography of its own. It reads configuration,
//! keys and certificates, and asks OpenSSH and OpenSSL what they do.

pub mod client;
pub mod fix;
pub mod model;
pub mod scan;
pub mod sshkey;
pub mod store;
pub mod system;

/// Where the daemon is found on the system bus.
pub const BUS_NAME: &str = "org.dyber.zernel.Pqcd";
pub const OBJECT_PATH: &str = "/org/dyber/zernel/Pqcd";
pub const INTERFACE: &str = "org.dyber.zernel.Pqcd1";

/// polkit actions: reading the report, and changing the machine.
pub const ACTION_READ: &str = "org.dyber.zernel.pqcd.read";
pub const ACTION_FIX: &str = "org.dyber.zernel.pqcd.fix";

/// Where scans and the record of changes are kept.
pub const STATE_DIR: &str = "/var/lib/zernel-pqcd";
