// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! zernel-pqcd: the post-quantum readiness daemon.
//!
//! It sits on the system bus as `org.dyber.zernel.Pqcd`, started on
//! demand. It scans this machine's cryptography, remembers the scans,
//! and applies or reverts the fixes of `zernel_pqcd::fix`. Reading needs
//! the polkit action `org.dyber.zernel.pqcd.read`, changing anything
//! needs `org.dyber.zernel.pqcd.fix`. Root needs neither.
//!
//! Every method answers with JSON: the types of `zernel_pqcd::model`,
//! `fix` and `store`.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use zbus::message::Header;
use zbus::object_server::SignalEmitter;
use zbus::zvariant::Value;
use zbus::{connection, fdo, interface, Connection};
use zernel_pqcd::model::Report;
use zernel_pqcd::store::{Action, Store};
use zernel_pqcd::system::RealHost;
use zernel_pqcd::{fix, scan, ACTION_FIX, ACTION_READ, BUS_NAME, OBJECT_PATH, STATE_DIR};

struct Service {
    host: Arc<RealHost>,
    store: Arc<Store>,
    /// One scan or change at a time.
    busy: tokio::sync::Mutex<()>,
}

fn internal(error: impl std::fmt::Display) -> fdo::Error {
    tracing::error!("{error}");
    fdo::Error::Failed(error.to_string())
}

fn json<T: serde::Serialize>(value: &T) -> fdo::Result<String> {
    serde_json::to_string(value).map_err(internal)
}

fn now() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true)
}

/// Who is calling, and may they? Returns the caller's user id.
///
/// Root may. Anyone else is put to polkit, which lets the user at the
/// machine read and asks for an administrator's password before a change.
/// Without polkit only root may.
async fn authorize(connection: &Connection, header: &Header<'_>, action: &str) -> fdo::Result<u32> {
    let sender = header
        .sender()
        .ok_or_else(|| fdo::Error::AccessDenied("The caller has no name on the bus.".into()))?
        .to_owned();
    let bus = fdo::DBusProxy::new(connection).await?;
    let uid = bus.get_connection_unix_user(sender.clone().into()).await?;
    if uid == 0 {
        return Ok(uid);
    }

    let mut subject: HashMap<&str, Value<'_>> = HashMap::new();
    subject.insert("name", Value::from(sender.as_str()));
    let details: HashMap<&str, &str> = HashMap::new();
    // Flag 1: polkit may ask the user for a password.
    let reply = connection
        .call_method(
            Some("org.freedesktop.PolicyKit1"),
            "/org/freedesktop/PolicyKit1/Authority",
            Some("org.freedesktop.PolicyKit1.Authority"),
            "CheckAuthorization",
            &(("system-bus-name", subject), action, details, 1u32, ""),
        )
        .await;
    let allowed = match reply {
        Ok(message) => {
            let (allowed, _challenge, _details): (bool, bool, HashMap<String, String>) =
                message.body().deserialize().map_err(internal)?;
            allowed
        }
        Err(error) => {
            tracing::warn!("polkit could not be asked, so only root is let in: {error}");
            false
        }
    };
    if allowed {
        Ok(uid)
    } else {
        Err(fdo::Error::AccessDenied(
            "Not authorised. An administrator can run this with sudo.".into(),
        ))
    }
}

impl Service {
    /// Scan and remember the result. The caller holds `busy`.
    async fn scan_and_store(&self) -> fdo::Result<Report> {
        let host = self.host.clone();
        let store = self.store.clone();
        tokio::task::spawn_blocking(move || {
            let report = scan::run(host.as_ref());
            store.save_report(&report).map(|()| report)
        })
        .await
        .map_err(internal)?
        .map_err(internal)
    }

    async fn change(
        &self,
        id: &str,
        apply: bool,
        header: Header<'_>,
        connection: &Connection,
        emitter: SignalEmitter<'_>,
    ) -> fdo::Result<String> {
        // Say no to what cannot be done before anyone types a password.
        match fix::check(id) {
            Ok(()) => {}
            Err(error @ fix::Error::Unknown(_)) => {
                return Err(fdo::Error::InvalidArgs(error.to_string()))
            }
            Err(error) => return Err(fdo::Error::NotSupported(error.to_string())),
        }
        let uid = authorize(connection, &header, ACTION_FIX).await?;
        let action = if apply { "apply" } else { "revert" };

        let _busy = self.busy.lock().await;
        let host = self.host.clone();
        let name = id.to_string();
        let result = tokio::task::spawn_blocking(move || {
            if apply {
                fix::apply(host.as_ref(), &name)
            } else {
                fix::revert(host.as_ref(), &name)
            }
        })
        .await
        .map_err(internal)?;

        let (ok, changed, message) = match &result {
            Ok(outcome) => (true, outcome.changed, outcome.message.clone()),
            Err(error) => (false, false, error.to_string()),
        };
        let how = match (ok, changed) {
            (true, true) => "done",
            (true, false) => "nothing to do",
            (false, _) => "failed",
        };
        tracing::info!("{action} {id} for uid {uid}: {how}");
        // The record is of changes and of attempts that failed. A request
        // that found nothing to do is neither.
        if changed || !ok {
            let record = Action {
                at: now(),
                fix: id.to_string(),
                action: action.to_string(),
                uid,
                ok,
                message,
            };
            self.store.record_action(&record).map_err(internal)?;
        }

        let outcome = result.map_err(|error| fdo::Error::Failed(error.to_string()))?;
        if outcome.changed {
            self.scan_and_store().await?;
            if let Err(error) = Self::changed(&emitter).await {
                tracing::warn!("the Changed signal could not be sent: {error}");
            }
        }
        json(&outcome)
    }
}

#[interface(name = "org.dyber.zernel.Pqcd1")]
impl Service {
    /// Look at the machine now. Answers with the report.
    async fn scan(
        &self,
        #[zbus(header)] header: Header<'_>,
        #[zbus(connection)] connection: &Connection,
        #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
    ) -> fdo::Result<String> {
        authorize(connection, &header, ACTION_READ).await?;
        let _busy = self.busy.lock().await;
        let report = self.scan_and_store().await?;
        if let Err(error) = Self::changed(&emitter).await {
            tracing::warn!("the Changed signal could not be sent: {error}");
        }
        json(&report)
    }

    /// The newest report. Scans first if there has been no scan yet.
    async fn report(
        &self,
        #[zbus(header)] header: Header<'_>,
        #[zbus(connection)] connection: &Connection,
    ) -> fdo::Result<String> {
        authorize(connection, &header, ACTION_READ).await?;
        let _busy = self.busy.lock().await;
        match self.store.latest_report().map_err(internal)? {
            Some(report) => json(&report),
            None => json(&self.scan_and_store().await?),
        }
    }

    /// The fixes Zernel has, and which are in place.
    async fn fixes(
        &self,
        #[zbus(header)] header: Header<'_>,
        #[zbus(connection)] connection: &Connection,
    ) -> fdo::Result<String> {
        authorize(connection, &header, ACTION_READ).await?;
        json(&fix::catalog(self.host.as_ref()))
    }

    /// Apply a fix. Answers with what was done.
    async fn apply_fix(
        &self,
        id: &str,
        #[zbus(header)] header: Header<'_>,
        #[zbus(connection)] connection: &Connection,
        #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
    ) -> fdo::Result<String> {
        self.change(id, true, header, connection, emitter).await
    }

    /// Take a fix out again.
    async fn revert_fix(
        &self,
        id: &str,
        #[zbus(header)] header: Header<'_>,
        #[zbus(connection)] connection: &Connection,
        #[zbus(signal_emitter)] emitter: SignalEmitter<'_>,
    ) -> fdo::Result<String> {
        self.change(id, false, header, connection, emitter).await
    }

    /// Past scores and changes, newest first.
    async fn history(
        &self,
        limit: u32,
        #[zbus(header)] header: Header<'_>,
        #[zbus(connection)] connection: &Connection,
    ) -> fdo::Result<String> {
        authorize(connection, &header, ACTION_READ).await?;
        json(&self.store.history(limit).map_err(internal)?)
    }

    /// There is a new report.
    #[zbus(signal)]
    async fn changed(emitter: &SignalEmitter<'_>) -> zbus::Result<()>;

    #[zbus(property)]
    fn version(&self) -> String {
        env!("CARGO_PKG_VERSION").to_string()
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    match std::env::args().nth(1).as_deref() {
        None => {}
        Some("--version") => {
            println!("zernel-pqcd {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        // One scan with the rights of whoever runs it, printed and not
        // stored. For looking at a machine without the bus.
        Some("--scan") => {
            println!(
                "{}",
                serde_json::to_string_pretty(&scan::run(&RealHost::new()))?
            );
            return Ok(());
        }
        Some(other) => {
            eprintln!("zernel-pqcd: unknown option {other}");
            eprintln!("usage: zernel-pqcd [--scan | --version]");
            std::process::exit(2);
        }
    }

    // The journal adds the time.
    tracing_subscriber::fmt()
        .with_ansi(false)
        .without_time()
        .with_writer(std::io::stderr)
        .init();

    // Set by systemd from StateDirectory=.
    let state = std::env::var_os("STATE_DIRECTORY")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(STATE_DIR));
    let service = Service {
        host: Arc::new(RealHost::new()),
        store: Arc::new(Store::open(&state.join("pqcd.db"))?),
        busy: tokio::sync::Mutex::new(()),
    };
    let _connection = connection::Builder::system()?
        .name(BUS_NAME)?
        .serve_at(OBJECT_PATH, service)?
        .build()
        .await?;
    tracing::info!(
        "zernel-pqcd {} is on the system bus as {BUS_NAME}",
        env!("CARGO_PKG_VERSION")
    );

    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
    tokio::select! {
        _ = terminate.recv() => {}
        _ = tokio::signal::ctrl_c() => {}
    }
    tracing::info!("zernel-pqcd is stopping");
    Ok(())
}
