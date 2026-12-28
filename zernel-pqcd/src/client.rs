// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! How other programs ask the daemon: over the system bus, with the
//! answers as the types of this crate.

use crate::fix::{Fix, Outcome};
use crate::model::Report;
use crate::store::History;

#[zbus::proxy(
    interface = "org.dyber.zernel.Pqcd1",
    default_service = "org.dyber.zernel.Pqcd",
    default_path = "/org/dyber/zernel/Pqcd",
    gen_blocking = false
)]
trait Pqcd {
    fn scan(&self) -> zbus::Result<String>;
    fn report(&self) -> zbus::Result<String>;
    fn fixes(&self) -> zbus::Result<String>;
    fn apply_fix(&self, id: &str) -> zbus::Result<String>;
    fn revert_fix(&self, id: &str) -> zbus::Result<String>;
    fn history(&self, limit: u32) -> zbus::Result<String>;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The daemon cannot be reached: there is no system bus here, or the
    /// daemon is not installed.
    Unavailable(String),
    /// The caller may not do this.
    Denied(String),
    /// The daemon answered that it did not work.
    Failed(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Unavailable(message) | Error::Denied(message) | Error::Failed(message) => {
                f.write_str(message)
            }
        }
    }
}

impl std::error::Error for Error {}

fn translate(error: zbus::Error) -> Error {
    match error {
        zbus::Error::MethodError(name, message, _) => {
            let message = message.unwrap_or_else(|| name.to_string());
            match name.as_str() {
                "org.freedesktop.DBus.Error.AccessDenied"
                | "org.freedesktop.DBus.Error.AuthFailed" => Error::Denied(message),
                "org.freedesktop.DBus.Error.ServiceUnknown"
                | "org.freedesktop.DBus.Error.NameHasNoOwner"
                | "org.freedesktop.DBus.Error.NoReply"
                | "org.freedesktop.DBus.Error.TimedOut" => Error::Unavailable(message),
                name if name.starts_with("org.freedesktop.DBus.Error.Spawn.") => {
                    Error::Unavailable(message)
                }
                _ => Error::Failed(message),
            }
        }
        other => Error::Unavailable(other.to_string()),
    }
}

fn parse<T: serde::de::DeserializeOwned>(text: zbus::Result<String>) -> Result<T, Error> {
    let text = text.map_err(translate)?;
    serde_json::from_str(&text)
        .map_err(|error| Error::Failed(format!("the daemon's answer could not be read: {error}")))
}

pub struct Client {
    proxy: PqcdProxy<'static>,
}

impl Client {
    pub async fn connect() -> Result<Client, Error> {
        let connection = zbus::Connection::system().await.map_err(translate)?;
        let proxy = PqcdProxy::new(&connection).await.map_err(translate)?;
        Ok(Client { proxy })
    }

    /// Look at the machine now.
    pub async fn scan(&self) -> Result<Report, Error> {
        parse(self.proxy.scan().await)
    }

    /// The newest scan the daemon has. It scans if it has none.
    pub async fn report(&self) -> Result<Report, Error> {
        parse(self.proxy.report().await)
    }

    pub async fn fixes(&self) -> Result<Vec<Fix>, Error> {
        parse(self.proxy.fixes().await)
    }

    pub async fn apply_fix(&self, id: &str) -> Result<Outcome, Error> {
        parse(self.proxy.apply_fix(id).await)
    }

    pub async fn revert_fix(&self, id: &str) -> Result<Outcome, Error> {
        parse(self.proxy.revert_fix(id).await)
    }

    pub async fn history(&self, limit: u32) -> Result<History, Error> {
        parse(self.proxy.history(limit).await)
    }
}
