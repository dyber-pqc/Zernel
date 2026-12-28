// Copyright (C) 2026 Dyber, Inc. — Proprietary

//! `zernel mcp`: a Model Context Protocol server over standard input and
//! output, so that an assistant can look at the runs, models and data
//! files of this machine. ML Studio's chat uses it, and so can any other
//! program that speaks the protocol.
//!
//! The protocol is JSON-RPC 2.0, one message per line (the stdio transport
//! of https://modelcontextprotocol.io). This server offers tools and
//! nothing else: no resources, no prompts, and it never asks the client
//! for anything. Standard output carries the protocol only; anything else
//! zernel has to say goes to standard error.

pub mod tools;

use serde_json::{json, Map, Value};
use std::io::{BufRead, Write};
use tools::Tools;

/// The versions of the protocol this server speaks, newest first. A client
/// asking for one of these gets it; a client asking for another gets the
/// newest, and decides itself whether it can go on.
pub const VERSIONS: [&str; 4] = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];

const INSTRUCTIONS: &str = "Read-only tools over what Zernel recorded on this machine: training runs started with `zernel run` (settings, metric histories, logs, what they used of the machine and the files they wrote), models saved with `zernel model save` and their ML-DSA signatures, and data files in the folders this server was given. Look a run up before saying anything about it. Nothing here changes, deletes or runs anything.";

/// `zernel mcp`: serves the tools on standard input and output. `roots`
/// are the folders data files may be read in; without any, the folder it
/// is started in, and with `no_data`, none.
pub fn run(roots: Vec<std::path::PathBuf>, no_data: bool) -> anyhow::Result<()> {
    let roots = if no_data {
        Vec::new()
    } else if roots.is_empty() {
        vec![std::env::current_dir()?]
    } else {
        roots
    };
    let mut real = Vec::new();
    for root in roots {
        let full = root
            .canonicalize()
            .map_err(|_| anyhow::anyhow!("the folder {} does not exist", root.display()))?;
        if !full.is_dir() {
            anyhow::bail!("{} is not a folder", root.display());
        }
        if !real.contains(&full) {
            real.push(full);
        }
    }
    let tools = Tools::new(tools::Places::of_this_user(real));
    serve(std::io::stdin().lock(), std::io::stdout().lock(), &tools)
}

/// Answers messages from `input` on `output` until the input ends.
pub fn serve(mut input: impl BufRead, mut output: impl Write, tools: &Tools) -> anyhow::Result<()> {
    let mut bytes = Vec::new();
    loop {
        bytes.clear();
        if input.read_until(b'\n', &mut bytes)? == 0 {
            return Ok(());
        }
        let line = String::from_utf8_lossy(&bytes);
        if line.trim().is_empty() {
            continue;
        }
        if let Some(reply) = answer(&line, tools) {
            output.write_all(reply.to_string().as_bytes())?;
            output.write_all(b"\n")?;
            output.flush()?;
        }
    }
}

/// The reply to one message, or nothing for a notification.
pub fn answer(line: &str, tools: &Tools) -> Option<Value> {
    let message: Value = match serde_json::from_str(line) {
        Ok(message) => message,
        Err(_) => return Some(error(Value::Null, -32700, "Parse error: not JSON.")),
    };
    let Value::Object(message) = message else {
        // Batches were taken out of the protocol in 2025-06-18.
        return Some(error(
            Value::Null,
            -32600,
            "Invalid request: one JSON object per message.",
        ));
    };
    let Some(method) = message.get("method").and_then(Value::as_str) else {
        // A reply to a request: this server sends none, so there is
        // nothing to do with it.
        return None;
    };
    let Some(id) = message.get("id") else {
        // A notification (initialized, cancelled): nothing to answer.
        return None;
    };
    if !(id.is_string() || id.is_i64() || id.is_u64()) {
        return Some(error(
            Value::Null,
            -32600,
            "Invalid request: an id is a string or a whole number.",
        ));
    }
    let id = id.clone();
    let empty = Map::new();
    let params = match message.get("params") {
        None | Some(Value::Null) => &empty,
        Some(Value::Object(params)) => params,
        Some(_) => return Some(error(id, -32602, "Invalid params: params is an object.")),
    };

    match method {
        "initialize" => {
            let asked = params.get("protocolVersion").and_then(Value::as_str);
            let version = asked
                .filter(|v| VERSIONS.contains(v))
                .unwrap_or(VERSIONS[0]);
            Some(result(
                id,
                json!({
                    "protocolVersion": version,
                    "capabilities": {"tools": {"listChanged": false}},
                    "serverInfo": {
                        "name": "zernel",
                        "title": "Zernel",
                        "version": env!("CARGO_PKG_VERSION")
                    },
                    "instructions": INSTRUCTIONS
                }),
            ))
        }
        "ping" => Some(result(id, json!({}))),
        "tools/list" => Some(result(id, json!({"tools": tools.definitions()}))),
        "tools/call" => {
            let Some(name) = params.get("name").and_then(Value::as_str) else {
                return Some(error(
                    id,
                    -32602,
                    "Invalid params: the name of a tool is needed.",
                ));
            };
            let arguments = match params.get("arguments") {
                None | Some(Value::Null) => &empty,
                Some(Value::Object(arguments)) => arguments,
                Some(_) => {
                    return Some(error(id, -32602, "Invalid params: arguments is an object."))
                }
            };
            // A tool that fails in a way nobody foresaw must not end the
            // server: the conversation goes on without that answer.
            let called = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                tools.call(name, arguments)
            }));
            match called {
                Ok(None) => Some(error(id, -32602, &format!("Unknown tool: {name}"))),
                Ok(Some(Ok(text))) => Some(result(
                    id,
                    json!({"content": [{"type": "text", "text": text}], "isError": false}),
                )),
                Ok(Some(Err(problem))) => Some(result(
                    id,
                    json!({"content": [{"type": "text", "text": problem}], "isError": true}),
                )),
                Err(_) => Some(result(
                    id,
                    json!({
                        "content": [{"type": "text", "text": format!("The tool {name} failed. This is a fault in zernel, not in what was asked.")}],
                        "isError": true
                    }),
                )),
            }
        }
        _ => Some(error(id, -32601, &format!("Method not found: {method}"))),
    }
}

fn result(id: Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}

fn error(id: Value, code: i64, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}

#[cfg(test)]
mod tests {
    use super::tools::Places;
    use super::*;

    fn tools() -> (tempfile::TempDir, Tools) {
        let home = tempfile::tempdir().unwrap();
        let runs_dir = home.path().join("experiments");
        let tools = Tools::new(Places {
            runs_db: runs_dir.join("experiments.db"),
            runs_dir,
            roots: vec![home.path().canonicalize().unwrap()],
        });
        (home, tools)
    }

    fn ask(tools: &Tools, message: Value) -> Option<Value> {
        answer(&message.to_string(), tools)
    }

    #[test]
    fn a_client_is_answered_in_the_version_it_asks_for_when_known() {
        let (_home, tools) = tools();
        for version in VERSIONS {
            let reply = ask(
                &tools,
                json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
                    "protocolVersion": version, "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}
                }}),
            )
            .unwrap();
            assert_eq!(reply["id"], 1);
            assert_eq!(reply["result"]["protocolVersion"], version);
            assert_eq!(reply["result"]["serverInfo"]["name"], "zernel");
            assert!(reply["result"]["capabilities"]["tools"].is_object());
        }
        let reply = ask(
            &tools,
            json!({"jsonrpc": "2.0", "id": "a", "method": "initialize", "params": {"protocolVersion": "2030-01-01"}}),
        )
        .unwrap();
        assert_eq!(reply["result"]["protocolVersion"], VERSIONS[0]);
        assert_eq!(reply["id"], "a");
    }

    #[test]
    fn tools_are_listed_and_called() {
        let (_home, tools) = tools();
        let list = ask(
            &tools,
            json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        )
        .unwrap();
        let names: Vec<&str> = list["result"]["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["name"].as_str().unwrap())
            .collect();
        assert!(names.contains(&"get_run") && names.contains(&"summarise_dataset"));

        let reply = ask(
            &tools,
            json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "list_runs", "arguments": {}}}),
        )
        .unwrap();
        assert_eq!(reply["result"]["isError"], false);
        assert_eq!(reply["result"]["content"][0]["type"], "text");
        assert!(reply["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("No runs are recorded"));

        // A tool that cannot do what was asked says so as a result, so that
        // the model reads it and can try again.
        let reply = ask(
            &tools,
            json!({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "get_run", "arguments": {}}}),
        )
        .unwrap();
        assert_eq!(reply["result"]["isError"], true);
        assert_eq!(reply["result"]["content"][0]["text"], "run_id is needed.");
    }

    #[test]
    fn what_is_not_a_request_of_this_protocol_is_answered_as_json_rpc_says() {
        let (_home, tools) = tools();
        let not_json = answer("{not json", &tools).unwrap();
        assert_eq!(not_json["error"]["code"], -32700);
        assert!(not_json["id"].is_null());
        let batch = ask(
            &tools,
            json!([{"jsonrpc": "2.0", "id": 1, "method": "ping"}]),
        )
        .unwrap();
        assert_eq!(batch["error"]["code"], -32600);
        let unknown = ask(
            &tools,
            json!({"jsonrpc": "2.0", "id": 5, "method": "resources/list"}),
        )
        .unwrap();
        assert_eq!(unknown["error"]["code"], -32601);
        let no_tool = ask(
            &tools,
            json!({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "rm", "arguments": {}}}),
        )
        .unwrap();
        assert_eq!(no_tool["error"]["code"], -32602);
        let bad_args = ask(
            &tools,
            json!({"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "get_run", "arguments": "x"}}),
        )
        .unwrap();
        assert_eq!(bad_args["error"]["code"], -32602);
        let bad_id = ask(
            &tools,
            json!({"jsonrpc": "2.0", "id": {"a": 1}, "method": "ping"}),
        )
        .unwrap();
        assert_eq!(bad_id["error"]["code"], -32600);
        // Notifications and replies get no answer.
        assert!(ask(
            &tools,
            json!({"jsonrpc": "2.0", "method": "notifications/initialized"})
        )
        .is_none());
        assert!(ask(&tools, json!({"jsonrpc": "2.0", "id": 9, "result": {}})).is_none());
        let pong = ask(&tools, json!({"jsonrpc": "2.0", "id": 8, "method": "ping"})).unwrap();
        assert_eq!(pong["result"], json!({}));
    }

    #[test]
    fn a_whole_session_goes_one_line_per_message() {
        let (_home, tools) = tools();
        let mut input = [
            json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}),
            json!({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        ]
        .iter()
        .map(|m| format!("{m}\n"))
        .collect::<String>()
        .into_bytes();
        // An empty line is passed over, and bytes that are not UTF-8 are
        // answered, not a reason to stop.
        input.extend_from_slice(b"\n\xff broken line\n");
        let mut output = Vec::new();
        serve(&input[..], &mut output, &tools).unwrap();
        let lines: Vec<Value> = String::from_utf8(output)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0]["id"], 1);
        assert_eq!(lines[1]["id"], 2);
        assert_eq!(lines[2]["error"]["code"], -32700);
    }
}
