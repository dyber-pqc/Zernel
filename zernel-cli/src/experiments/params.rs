// Copyright (C) 2026 Dyber, Inc. — Proprietary

//! The settings of a run, read from the arguments given to its script.
//!
//! `zernel run train.py --lr 3e-4 --epochs=10 --amp` records
//! `lr = 0.0003`, `epochs = 10` and `amp = true`. Arguments without a name
//! are not recorded: there is nothing to call them.

use serde_json::Value;
use std::collections::HashMap;

/// Kept in place of a value whose name suggests a secret.
pub const HIDDEN: &str = "(hidden)";

/// Parts of a name that mark its value as a secret. The record is a plain
/// file in the home folder and is shown in lists, so these are not kept.
const SECRET_HINTS: [&str; 8] = [
    "key",
    "token",
    "secret",
    "password",
    "passwd",
    "credential",
    "auth",
    "bearer",
];

pub fn from_args(args: &[String]) -> HashMap<String, Value> {
    let mut found = HashMap::new();
    let mut i = 0;
    while i < args.len() {
        let Some(name) = option_name(&args[i]) else {
            i += 1;
            continue;
        };
        let (name, value) = match name.split_once('=') {
            Some((name, value)) => (name, Some(value)),
            None => match args.get(i + 1) {
                Some(next) if option_name(next).is_none() => {
                    i += 1;
                    (name, Some(next.as_str()))
                }
                _ => (name, None),
            },
        };
        if !name.is_empty() {
            let value = if looks_secret(name) {
                Value::String(HIDDEN.into())
            } else {
                value.map(parse).unwrap_or(Value::Bool(true))
            };
            found.insert(name.to_string(), value);
        }
        i += 1;
    }
    found
}

/// The name of an option, without its dashes, or `None` for a plain value.
/// A negative number is a value, not an option.
fn option_name(arg: &str) -> Option<&str> {
    if let Some(name) = arg.strip_prefix("--") {
        return (!name.is_empty() && !name.starts_with('-')).then_some(name);
    }
    let name = arg.strip_prefix('-')?;
    let number = name.starts_with(|c: char| c.is_ascii_digit() || c == '.');
    (!name.is_empty() && !number).then_some(name)
}

fn looks_secret(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    SECRET_HINTS.iter().any(|hint| name.contains(hint))
}

fn parse(value: &str) -> Value {
    if let Ok(n) = value.parse::<i64>() {
        return Value::from(n);
    }
    if let Ok(x) = value.parse::<f64>() {
        if let Some(number) = serde_json::Number::from_f64(x) {
            return Value::Number(number);
        }
    }
    match value {
        "true" | "True" => Value::Bool(true),
        "false" | "False" => Value::Bool(false),
        _ => Value::String(value.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn named_arguments_become_settings() {
        let found = from_args(&args(&[
            "--lr",
            "3e-4",
            "--epochs=10",
            "--amp",
            "--model",
            "resnet50",
            "-b",
            "64",
        ]));
        assert_eq!(found["lr"], json!(0.0003));
        assert_eq!(found["epochs"], json!(10));
        assert_eq!(found["amp"], json!(true));
        assert_eq!(found["model"], json!("resnet50"));
        assert_eq!(found["b"], json!(64));
        assert_eq!(found.len(), 5);
    }

    #[test]
    fn a_negative_number_is_a_value() {
        let found = from_args(&args(&["--offset", "-1", "--scale", "-0.5"]));
        assert_eq!(found["offset"], json!(-1));
        assert_eq!(found["scale"], json!(-0.5));
    }

    #[test]
    fn a_flag_before_another_option_is_true() {
        let found = from_args(&args(&["--amp", "--lr", "0.1"]));
        assert_eq!(found["amp"], json!(true));
        assert_eq!(found["lr"], json!(0.1));
    }

    #[test]
    fn arguments_without_a_name_are_not_recorded() {
        let found = from_args(&args(&["data/train", "--epochs", "3", "extra"]));
        assert_eq!(found.len(), 1);
        assert_eq!(found["epochs"], json!(3));
    }

    #[test]
    fn secrets_are_not_kept() {
        let found = from_args(&args(&[
            "--api-key",
            "sk-live-123",
            "--hf_token=hf_abc",
            "--wandb-auth",
            "xyz",
            "--password",
            "hunter2",
        ]));
        for name in ["api-key", "hf_token", "wandb-auth", "password"] {
            assert_eq!(found[name], json!(HIDDEN), "{name}");
        }
        let text = serde_json::to_string(&found).unwrap();
        assert!(!text.contains("sk-live"));
        assert!(!text.contains("hf_abc"));
        assert!(!text.contains("xyz"));
        assert!(!text.contains("hunter2"));
    }

    #[test]
    fn booleans_and_text_keep_their_kind() {
        let found = from_args(&args(&["--shuffle", "false", "--name", "run 7"]));
        assert_eq!(found["shuffle"], json!(false));
        assert_eq!(found["name"], json!("run 7"));
    }

    #[test]
    fn no_arguments_give_no_settings() {
        assert!(from_args(&[]).is_empty());
        assert!(from_args(&args(&["-", "--", "---x"])).is_empty());
    }
}
