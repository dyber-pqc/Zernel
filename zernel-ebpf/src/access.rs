// Copyright (C) 2026 Dyber, Inc. - GPL-2.0

//! Who may read zerneld's figures.
//!
//! zerneld listens on 127.0.0.1 unless it is told otherwise, and what
//! connects from this machine needs nothing more: ML Studio, `zernel
//! watch`, `zernel doctor` and the dashboard all connect there. It listens
//! on another address only with a token (`--token-file`), and a connection
//! from another machine must then present it, as `Authorization: Bearer
//! <token>` or as `?token=<token>` in the address. Without that, it used to
//! answer anyone who could reach ports 9091 and 9092.

use anyhow::{bail, Context, Result};
use std::net::{IpAddr, SocketAddr};
use std::path::Path;

/// The shortest token zerneld accepts. There is no lockout after wrong
/// guesses, so the token has to be long enough not to be guessed.
pub const MIN_TOKEN_LEN: usize = 24;

/// What zerneld checks on each connection.
#[derive(Clone)]
pub struct Access {
    token: Option<String>,
}

impl Access {
    pub fn new(token: Option<String>) -> Self {
        Self { token }
    }

    /// Whether a connection from `peer` that presented `authorization`
    /// (the header) and `query` (the part of the address after `?`) may
    /// read the figures. One from this machine always may.
    pub fn allows(
        &self,
        peer: SocketAddr,
        authorization: Option<&str>,
        query: Option<&str>,
    ) -> bool {
        if is_loopback(peer.ip()) {
            return true;
        }
        let Some(token) = self.token.as_deref() else {
            return false;
        };
        let bearer = authorization
            .and_then(|value| value.strip_prefix("Bearer "))
            .map(str::trim);
        let from_query =
            query.and_then(|q| q.split('&').find_map(|pair| pair.strip_prefix("token=")));
        [bearer, from_query]
            .into_iter()
            .flatten()
            .any(|given| same(given.as_bytes(), token.as_bytes()))
    }
}

/// The address to listen on, refused when it reaches beyond this machine
/// and no token was given.
pub fn check_listen(listen: IpAddr, token: Option<&str>) -> Result<()> {
    if !is_loopback(listen) && token.is_none() {
        bail!(
            "zerneld listens on {listen} only with a token, which other machines must \
             present: give one with --token-file (ZERNEL_TOKEN_FILE), or listen on 127.0.0.1"
        );
    }
    Ok(())
}

/// The token in `path`: its first line, at least MIN_TOKEN_LEN characters,
/// in a file that other users cannot read.
pub fn read_token(path: &Path) -> Result<String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(path)
            .with_context(|| format!("cannot read the token file {}", path.display()))?
            .permissions()
            .mode();
        if mode & 0o004 != 0 {
            bail!(
                "the token file {} can be read by every user: chmod 600 it",
                path.display()
            );
        }
    }
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("cannot read the token file {}", path.display()))?;
    let token = text.lines().next().unwrap_or("").trim().to_string();
    if token.chars().count() < MIN_TOKEN_LEN {
        bail!(
            "the token in {} is shorter than {MIN_TOKEN_LEN} characters",
            path.display()
        );
    }
    if token.contains(char::is_whitespace) || token.contains('&') {
        bail!(
            "the token in {} may not contain spaces or &",
            path.display()
        );
    }
    Ok(token)
}

fn is_loopback(ip: IpAddr) -> bool {
    ip.to_canonical().is_loopback()
}

/// Compares in a time that does not depend on where the two differ.
fn same(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOKEN: &str = "c0ffee-c0ffee-c0ffee-c0ffee";

    fn peer(addr: &str) -> SocketAddr {
        addr.parse().expect("valid address")
    }

    #[test]
    fn this_machine_needs_no_token() {
        let open = Access::new(None);
        assert!(open.allows(peer("127.0.0.1:5000"), None, None));
        assert!(open.allows(peer("[::1]:5000"), None, None));
        assert!(open.allows(peer("[::ffff:127.0.0.1]:5000"), None, None));
    }

    #[test]
    fn another_machine_needs_the_token() {
        let open = Access::new(None);
        assert!(!open.allows(peer("10.0.0.5:5000"), None, None));
        let guarded = Access::new(Some(TOKEN.into()));
        assert!(!guarded.allows(peer("10.0.0.5:5000"), None, None));
        assert!(!guarded.allows(peer("10.0.0.5:5000"), Some("Bearer wrong"), None));
        assert!(!guarded.allows(peer("10.0.0.5:5000"), None, Some("token=c0ffee")));
        assert!(guarded.allows(
            peer("10.0.0.5:5000"),
            Some(&format!("Bearer {TOKEN}")),
            None
        ));
        assert!(guarded.allows(
            peer("10.0.0.5:5000"),
            None,
            Some(&format!("a=1&token={TOKEN}"))
        ));
        assert!(!guarded.allows(peer("[2001:db8::1]:5000"), Some("Basic abc"), None));
    }

    #[test]
    fn listening_beyond_this_machine_needs_a_token() {
        assert!(check_listen("127.0.0.1".parse().unwrap(), None).is_ok());
        assert!(check_listen("::1".parse().unwrap(), None).is_ok());
        assert!(check_listen("0.0.0.0".parse().unwrap(), None).is_err());
        assert!(check_listen("192.168.1.10".parse().unwrap(), None).is_err());
        assert!(check_listen("0.0.0.0".parse().unwrap(), Some(TOKEN)).is_ok());
    }

    #[test]
    fn comparison_needs_every_byte() {
        assert!(same(b"abc", b"abc"));
        assert!(!same(b"abc", b"abd"));
        assert!(!same(b"abc", b"abcd"));
    }

    #[cfg(unix)]
    #[test]
    fn the_token_file_must_be_private_and_long() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("zerneld-token-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("token");

        std::fs::write(&file, format!("{TOKEN}\n")).unwrap();
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(read_token(&file).is_err());
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(read_token(&file).unwrap(), TOKEN);

        std::fs::write(&file, "short\n").unwrap();
        assert!(read_token(&file).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
