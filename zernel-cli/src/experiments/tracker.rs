// Copyright (C) 2026 Dyber, Inc. — Proprietary

use regex::Regex;
use std::collections::HashMap;

/// Extracts metrics from training script stdout.
///
/// Recognizes common patterns:
/// - `loss: 1.234` or `loss=1.234`
/// - `accuracy: 0.95` or `acc=0.95`
/// - tqdm-style progress bars with metric suffixes
/// - HuggingFace Trainer log format: `{'loss': 2.1, 'learning_rate': 5e-05}`
///
/// A value is a number as Python prints one: `0.5`, `-0.5`, `1.5e-05`, and
/// also `nan` and `inf`. Those two are given as they are, NaN and infinity:
/// a loss that stops being a number is the most important thing a run can
/// say, and whoever keeps the values decides what to do with them.
pub struct MetricExtractor {
    patterns: Vec<CompiledPattern>,
}

struct CompiledPattern {
    name: String,
    regex: Regex,
}

impl MetricExtractor {
    pub fn new() -> Self {
        // Between a name and its value: a closing quote, as in a printed
        // Python dict, then colons, equals signs or spaces.
        const SEP: &str = r#"['"]?[=:\s]+"#;
        // A number as Python prints it, or nan or inf. The word boundary
        // keeps "loss inflated" from being read as an infinite loss.
        const NUM: &str = r"([-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:e[-+]?[0-9]+)?|[-+]?(?:nan|inf(?:inity)?)\b)";
        let patterns = [
            ("loss", r"\bloss", NUM),
            ("accuracy", r"\b(?:accuracy|acc)", NUM),
            ("grad_norm", r"\bgrad_norm", NUM),
            ("learning_rate", r"\b(?:learning_rate|lr)", NUM),
            ("throughput", r"\b(?:throughput|samples/s|it/s)", NUM),
            ("epoch", r"\bepoch", NUM),
            ("step", r"\b(?:step|global_step)", r"([0-9]+)"),
            ("perplexity", r"\b(?:perplexity|ppl)", NUM),
            ("eval_loss", r"\beval_loss", NUM),
        ];

        Self {
            patterns: patterns
                .into_iter()
                .filter_map(|(name, label, value)| {
                    Regex::new(&format!("(?i){label}{SEP}{value}"))
                        .ok()
                        .map(|regex| CompiledPattern {
                            name: name.to_string(),
                            regex,
                        })
                })
                .collect(),
        }
    }

    /// Parse a line of stdout and extract any recognized metrics.
    pub fn extract_from_line(&self, line: &str) -> HashMap<String, f64> {
        let mut metrics = HashMap::new();

        for pattern in &self.patterns {
            if let Some(caps) = pattern.regex.captures(line) {
                if let Some(m) = caps.get(1) {
                    if let Ok(val) = m.as_str().parse::<f64>() {
                        metrics.insert(pattern.name.clone(), val);
                    }
                }
            }
        }

        metrics
    }
}

/// Generates a unique experiment ID.
pub fn generate_experiment_id() -> String {
    let now = chrono::Utc::now();
    let short_uuid = &uuid::Uuid::new_v4().to_string()[..8];
    format!("exp-{}-{}", now.format("%Y%m%d-%H%M%S"), short_uuid)
}

/// Get the zernel data directory (~/.zernel/).
pub fn zernel_dir() -> std::path::PathBuf {
    dirs::home_dir()
        .unwrap_or_else(|| std::path::PathBuf::from("."))
        .join(".zernel")
}

/// The folder that holds the log, the metric history and the liveness marker
/// of one run.
pub fn experiment_dir(id: &str) -> std::path::PathBuf {
    zernel_dir().join("experiments").join(id)
}

/// True for an id as `generate_experiment_id` makes them. Anything else is
/// never turned into a path.
pub fn is_experiment_id(id: &str) -> bool {
    id.starts_with("exp-")
        && id.len() <= 64
        && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
}

/// Get the experiments database path.
pub fn experiments_db_path() -> std::path::PathBuf {
    let dir = zernel_dir().join("experiments");
    std::fs::create_dir_all(&dir).ok();
    dir.join("experiments.db")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_loss() {
        let ext = MetricExtractor::new();
        let m = ext.extract_from_line("Epoch 1/10, loss: 1.2345, accuracy: 0.876");
        assert!((m["loss"] - 1.2345).abs() < 0.0001);
        assert!((m["accuracy"] - 0.876).abs() < 0.001);
    }

    #[test]
    fn extract_equals_format() {
        let ext = MetricExtractor::new();
        let m = ext.extract_from_line("loss=0.456 lr=3e-4 grad_norm=0.89");
        assert!((m["loss"] - 0.456).abs() < 0.001);
        assert!((m["grad_norm"] - 0.89).abs() < 0.01);
    }

    #[test]
    fn extract_huggingface_format() {
        let ext = MetricExtractor::new();
        // HF Trainer logs: {'loss': 2.1, 'learning_rate': 5e-05, 'epoch': 0.5}
        // The regex uses \b word boundary, which fires after the ' quote
        let m = ext.extract_from_line("loss: 2.1, learning_rate: 5e-05, epoch: 0.5");
        assert!((m["loss"] - 2.1).abs() < 0.01);
        assert!((m["epoch"] - 0.5).abs() < 0.01);
    }

    #[test]
    fn extract_step() {
        let ext = MetricExtractor::new();
        let m = ext.extract_from_line("Step 4821/10000, loss: 1.23");
        assert_eq!(m["step"], 4821.0);
    }

    #[test]
    fn a_dict_printed_by_the_trainer_of_hugging_face_is_read() {
        let ext = MetricExtractor::new();
        let m = ext.extract_from_line(
            "{'loss': 0.6875, 'grad_norm': 1.25, 'learning_rate': 4.5e-05, 'epoch': 0.25}",
        );
        assert!((m["loss"] - 0.6875).abs() < 1e-9);
        assert!((m["grad_norm"] - 1.25).abs() < 1e-9);
        assert!((m["learning_rate"] - 4.5e-05).abs() < 1e-12);
        assert!((m["epoch"] - 0.25).abs() < 1e-9);
        let m = ext.extract_from_line(r#"{"loss": 1.5, "eval_loss": 1.7}"#);
        assert_eq!(m["loss"], 1.5);
        assert_eq!(m["eval_loss"], 1.7);
    }

    #[test]
    fn numbers_are_read_whole_as_python_prints_them() {
        let ext = MetricExtractor::new();
        // Once read as 1.5: a hundred thousand times too big.
        let m = ext.extract_from_line("step 900 loss: 1.5e-05 lr=3E-4");
        assert!((m["loss"] - 1.5e-05).abs() < 1e-15);
        assert!((m["learning_rate"] - 3e-4).abs() < 1e-15);
        let m = ext.extract_from_line("loss=-0.25 acc .5");
        assert_eq!(m["loss"], -0.25);
        assert_eq!(m["accuracy"], 0.5);
    }

    #[test]
    fn a_loss_that_is_not_a_number_is_read_as_such() {
        let ext = MetricExtractor::new();
        assert!(ext.extract_from_line("step 40 loss: nan")["loss"].is_nan());
        assert!(ext.extract_from_line("loss=NaN")["loss"].is_nan());
        assert_eq!(ext.extract_from_line("loss: inf")["loss"], f64::INFINITY);
        assert_eq!(
            ext.extract_from_line("'loss': -inf")["loss"],
            f64::NEG_INFINITY
        );
        // A word that begins as these do is not one of them.
        assert!(ext
            .extract_from_line("the loss inflated after the warmup")
            .is_empty());
        assert!(ext.extract_from_line("loss nanny").is_empty());
    }

    #[test]
    fn no_match_returns_empty() {
        let ext = MetricExtractor::new();
        let m = ext.extract_from_line("Loading dataset from disk...");
        assert!(m.is_empty());
    }

    #[test]
    fn only_generated_ids_pass_as_ids() {
        assert!(is_experiment_id(&generate_experiment_id()));
        assert!(!is_experiment_id("../../etc"));
        assert!(!is_experiment_id("exp-../x"));
        assert!(!is_experiment_id("other-1"));
        assert!(!is_experiment_id(""));
    }

    #[test]
    fn experiment_id_is_unique() {
        let a = generate_experiment_id();
        let b = generate_experiment_id();
        assert_ne!(a, b);
        assert!(a.starts_with("exp-"));
    }
}
