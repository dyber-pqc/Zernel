// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! Where the console's data comes from: the readiness service
//! `zernel-pqcd`, asked on a thread of its own so that the window never
//! waits. Nothing shown is made up here. Where the service cannot be
//! reached the machine is scanned directly with the user's own rights,
//! and the console says so.

use std::sync::mpsc::{channel, Receiver, Sender};
use zernel_pqcd::client::{self, Client};
use zernel_pqcd::fix::{self, Fix, Outcome};
use zernel_pqcd::model::Report;
use zernel_pqcd::store::History;
use zernel_pqcd::system::RealHost;

/// What the window asks for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Request {
    /// The newest report the service has, with the fixes and the history.
    Load,
    /// Look at the machine now.
    Scan,
    Apply(String),
    Revert(String),
}

/// Everything read from the service at one moment.
#[derive(Debug, Clone, Default)]
pub struct Snapshot {
    pub report: Option<Report>,
    pub fixes: Vec<Fix>,
    pub history: History,
    /// The service could not be reached, so this is a scan made here.
    pub direct: bool,
}

/// What comes back.
#[derive(Debug)]
pub enum Reply {
    Snapshot(Snapshot),
    /// A fix was applied or taken out. The snapshot after it follows.
    Changed(Outcome),
    Failed(Failure),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Failure {
    /// What was being done, as a phrase: "Scanning this machine".
    pub doing: String,
    pub message: String,
    /// The user was not let in, or closed the password prompt.
    pub denied: bool,
}

/// The window's end of the thread.
pub struct Backend {
    requests: Sender<Request>,
    pub replies: Receiver<Reply>,
}

impl Backend {
    /// Start the thread. `wake` is called whenever a reply is waiting.
    pub fn start(wake: impl Fn() + Send + 'static) -> Backend {
        let (requests, inbox) = channel::<Request>();
        let (outbox, replies) = channel::<Reply>();
        std::thread::Builder::new()
            .name("readiness-service".into())
            .spawn(move || {
                let runtime = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(runtime) => runtime,
                    Err(error) => {
                        let _ = outbox.send(Reply::Failed(Failure {
                            doing: "Starting".into(),
                            message: error.to_string(),
                            denied: false,
                        }));
                        wake();
                        return;
                    }
                };
                while let Ok(request) = inbox.recv() {
                    for reply in runtime.block_on(answer(&request)) {
                        if outbox.send(reply).is_err() {
                            return;
                        }
                    }
                    wake();
                }
            })
            .expect("the thread for the readiness service could not be started");
        Backend { requests, replies }
    }

    pub fn send(&self, request: Request) {
        // The thread only ends with the window.
        let _ = self.requests.send(request);
    }
}

fn failure(doing: &str, error: client::Error) -> Reply {
    let denied = matches!(error, client::Error::Denied(_));
    let message = match error {
        client::Error::Denied(_) => {
            "You were not authorised. An administrator's password is needed for this.".to_string()
        }
        client::Error::Unavailable(_) => {
            "The readiness service (zernel-pqcd) is not running on this machine.".to_string()
        }
        client::Error::Failed(message) => message,
    };
    Reply::Failed(Failure {
        doing: doing.to_string(),
        message,
        denied,
    })
}

/// A scan made here, without the service: what `zernel pqc scan` does in
/// the same situation.
async fn direct_snapshot() -> Snapshot {
    let scanned = tokio::task::spawn_blocking(|| {
        let host = RealHost::new();
        (zernel_pqcd::scan::run(&host), fix::catalog(&host))
    })
    .await;
    match scanned {
        Ok((report, fixes)) => Snapshot {
            report: Some(report),
            fixes,
            history: History::default(),
            direct: true,
        },
        Err(_) => Snapshot {
            direct: true,
            ..Snapshot::default()
        },
    }
}

async fn snapshot(client: &Client, fresh: bool) -> Result<Snapshot, client::Error> {
    let report = if fresh {
        client.scan().await?
    } else {
        client.report().await?
    };
    Ok(Snapshot {
        report: Some(report),
        fixes: client.fixes().await?,
        history: client.history(200).await?,
        direct: false,
    })
}

async fn answer(request: &Request) -> Vec<Reply> {
    let client = Client::connect().await;
    match request {
        Request::Load | Request::Scan => {
            let fresh = *request == Request::Scan;
            let doing = if fresh {
                "Scanning this machine"
            } else {
                "Reading the report"
            };
            let read = match &client {
                Ok(client) => snapshot(client, fresh).await,
                Err(error) => Err(error.clone()),
            };
            match read {
                Ok(snapshot) => vec![Reply::Snapshot(snapshot)],
                Err(client::Error::Unavailable(_)) => {
                    vec![Reply::Snapshot(direct_snapshot().await)]
                }
                Err(error) => vec![failure(doing, error)],
            }
        }
        Request::Apply(id) | Request::Revert(id) => {
            let apply = matches!(request, Request::Apply(_));
            let doing = if apply {
                "Applying the fix"
            } else {
                "Taking the fix out"
            };
            let client = match client {
                Ok(client) => client,
                Err(error) => return vec![failure(doing, error)],
            };
            let changed = if apply {
                client.apply_fix(id).await
            } else {
                client.revert_fix(id).await
            };
            match changed {
                Ok(outcome) => {
                    let mut replies = vec![Reply::Changed(outcome)];
                    match snapshot(&client, false).await {
                        Ok(snapshot) => replies.push(Reply::Snapshot(snapshot)),
                        Err(error) => replies.push(failure("Reading the report", error)),
                    }
                    replies
                }
                Err(error) => vec![failure(doing, error)],
            }
        }
    }
}
