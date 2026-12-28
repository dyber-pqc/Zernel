// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! Machines reached over SSH, and runs on them.
//!
//! A machine is a host of the user's own `~/.ssh/config`. Zernel talks to
//! it only through the system's `ssh`, with the keys, agent and jump hosts
//! set there, and insists on three things (see `ssh`):
//!
//! - a host key that is known and has not changed;
//! - nothing anyone typed reaching a remote shell unquoted;
//! - one connection for everything a run does on the machine.
//!
//! `zernel run --on <machine>` copies the folder there, starts the script
//! in a session of its own, and follows it from here: what it prints, its
//! metrics and what it uses of the machine are recorded in the run's
//! folder here, as for a run on this machine. The run goes on when the
//! connection is lost; `zernel run --attach <id>` follows it again. The
//! files it writes stay on the machine until one is fetched.
//!
//! See docs/remote-machines.md.

pub mod config;
pub mod kex;
pub mod machines;
pub mod run;
pub mod ssh;
pub mod sync;
