// Copyright (C) 2026 Dyber, Inc. — Proprietary

//! A summary of a table of data: what each column holds, what is missing
//! and what repeats.
//!
//! Reads CSV, TSV, JSON Lines and Parquet in one pass without loading the
//! file, so it works on files larger than memory. `zernel data profile` prints it,
//! and with `--json` gives it to other programs, Zernel ML Studio first
//! among them. The JSON is a contract: `schema` goes up when a field is
//! removed or changes meaning.

use super::pq::{Held, ParquetFile};
use anyhow::{Context, Result};
use serde::Serialize;
use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

pub const SCHEMA: u32 = 1;

/// Rows shown as they are unless another number is asked for.
pub const DEFAULT_PREVIEW_ROWS: usize = 50;
/// Different values followed per column. Past this the count is "at least".
const DISTINCT_CAP: usize = 10_000;
/// Most frequent values reported per column.
const TOP_VALUES: usize = 12;
/// Rows compared for exact copies. Past this the file is too large to say.
const DUPLICATE_ROW_CAP: usize = 5_000_000;
/// Characters of a value shown in the preview and among the top values.
const SHOWN_CHARS: usize = 160;
/// A label column with more classes than this is not treated as one.
const MAX_CLASSES: u64 = 100;
/// The share of rows a column must lack before it is pointed out.
const MISSING_WORTH_SAYING: f64 = 0.05;
/// How many times larger the biggest class is than the smallest before the
/// balance is pointed out.
const IMBALANCE_WORTH_SAYING: f64 = 10.0;

/// What an empty cell looks like in files in the wild, compared without
/// regard to case.
const MISSING: [&str; 6] = ["", "na", "n/a", "nan", "null", "none"];

/// Names a column of labels usually goes by.
const LABEL_NAMES: [&str; 8] = [
    "label",
    "labels",
    "target",
    "class",
    "category",
    "y",
    "sentiment",
    "intent",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Format {
    Csv,
    Tsv,
    Jsonl,
    Parquet,
}

impl Format {
    /// The format a file name promises, or `None` for one this cannot read.
    pub fn of(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        match ext.as_str() {
            "csv" => Some(Format::Csv),
            "tsv" | "tab" => Some(Format::Tsv),
            "jsonl" | "ndjson" => Some(Format::Jsonl),
            // Not .pq: Power Query files end so too.
            "parquet" => Some(Format::Parquet),
            _ => None,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Format::Csv => "CSV",
            Format::Tsv => "TSV",
            Format::Jsonl => "JSON Lines",
            Format::Parquet => "Parquet",
        }
    }
}

/// What the values of a column are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// Whole numbers.
    Integer,
    /// Numbers, at least one with a fraction.
    Number,
    /// true and false.
    Boolean,
    Text,
    /// Lists or objects (JSON Lines and Parquet).
    Nested,
    /// More than one of the above.
    Mixed,
    /// No value in any row.
    Empty,
}

impl Kind {
    pub fn label(self) -> &'static str {
        match self {
            Kind::Integer => "integer",
            Kind::Number => "number",
            Kind::Boolean => "boolean",
            Kind::Text => "text",
            Kind::Nested => "nested",
            Kind::Mixed => "mixed",
            Kind::Empty => "empty",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TopValue {
    pub value: String,
    pub count: u64,
}

#[derive(Debug, Serialize)]
pub struct Column {
    pub name: String,
    pub kind: Kind,
    /// Rows with no value here.
    pub missing: u64,
    /// Different values. A lower bound when `distinct_capped`.
    pub distinct: u64,
    pub distinct_capped: bool,
    /// Of the numbers in the column, when it has any.
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub mean: Option<f64>,
    pub std_dev: Option<f64>,
    /// Of the text values, in characters, when it has any.
    pub min_length: Option<u64>,
    pub max_length: Option<u64>,
    /// The most frequent values, most frequent first. Empty when the
    /// column has too many different values to follow.
    pub top: Vec<TopValue>,
}

/// Something about the data worth a look before training on it.
#[derive(Debug, Serialize)]
pub struct Finding {
    pub kind: &'static str,
    pub column: Option<String>,
    pub message: String,
}

#[derive(Debug, Serialize)]
pub struct Preview {
    pub rows: Vec<Vec<String>>,
}

#[derive(Debug, Serialize)]
pub struct Profile {
    pub schema: u32,
    pub path: String,
    pub format: Format,
    pub size_bytes: u64,
    pub rows: u64,
    pub columns: Vec<Column>,
    /// Rows that are exact copies of an earlier row. `None` when the file
    /// has too many rows to compare.
    pub duplicate_rows: Option<u64>,
    /// The column that looks like the labels, if one does.
    pub label_column: Option<String>,
    pub findings: Vec<Finding>,
    pub preview: Preview,
}

/// Reads a file and summarises it.
pub fn profile(path: &Path, preview_rows: usize, header: bool) -> Result<Profile> {
    let format = Format::of(path).ok_or_else(|| {
        anyhow::anyhow!(
            "{} is not a kind of file this reads. It reads .csv, .tsv, .jsonl, .ndjson and .parquet.",
            path.display()
        )
    })?;
    if format == Format::Parquet {
        let size_bytes = std::fs::metadata(path)
            .with_context(|| format!("cannot open {}", path.display()))?
            .len();
        let mut table = Table::new(preview_rows);
        read_parquet(path, &mut table)?;
        return Ok(table.finish(path, format, size_bytes));
    }
    let file =
        std::fs::File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let size_bytes = file.metadata()?.len();
    let reader = BufReader::with_capacity(1 << 20, file);

    let mut table = Table::new(preview_rows);
    match format {
        Format::Csv | Format::Tsv => read_delimited(reader, format, header, &mut table)?,
        Format::Jsonl | Format::Parquet => read_json_lines(reader, &mut table)?,
    }
    Ok(table.finish(path, format, size_bytes))
}

// ------------------------------------------------------------- one column

/// What is gathered about a column while reading.
#[derive(Default)]
struct Gather {
    name: String,
    seen: u64,
    missing: u64,
    integers: u64,
    fractions: u64,
    booleans: u64,
    texts: u64,
    nested: u64,
    // Running mean and spread of the numbers (Welford).
    count: u64,
    mean: f64,
    spread: f64,
    min: f64,
    max: f64,
    min_length: u64,
    max_length: u64,
    /// Values by their hash: how often, and how to show them.
    values: HashMap<u64, (u64, String)>,
    capped: bool,
}

/// One value of a cell, as far as its kind goes.
enum Cell<'a> {
    Missing,
    Integer(f64),
    Fraction(f64),
    Boolean,
    Text(&'a str),
    Nested,
}

impl Gather {
    fn named(name: String) -> Self {
        Self {
            name,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            min_length: u64::MAX,
            ..Self::default()
        }
    }

    fn add(&mut self, cell: Cell, shown: &str) {
        self.seen += 1;
        match cell {
            Cell::Missing => {
                self.missing += 1;
                return;
            }
            Cell::Integer(x) => {
                self.integers += 1;
                self.number(x);
            }
            Cell::Fraction(x) => {
                self.fractions += 1;
                self.number(x);
            }
            Cell::Boolean => self.booleans += 1,
            Cell::Text(text) => {
                self.texts += 1;
                let length = text.chars().count() as u64;
                self.min_length = self.min_length.min(length);
                self.max_length = self.max_length.max(length);
            }
            Cell::Nested => self.nested += 1,
        }

        if self.capped {
            return;
        }
        let key = hash_of(shown);
        if let Some(entry) = self.values.get_mut(&key) {
            entry.0 += 1;
        } else if self.values.len() >= DISTINCT_CAP {
            // Too many different values to follow. What was counted so far
            // says nothing about which are the most frequent, so drop it.
            self.capped = true;
            self.values = HashMap::new();
        } else {
            self.values.insert(key, (1, shorten(shown)));
        }
    }

    fn number(&mut self, x: f64) {
        self.count += 1;
        let delta = x - self.mean;
        self.mean += delta / self.count as f64;
        self.spread += delta * (x - self.mean);
        self.min = self.min.min(x);
        self.max = self.max.max(x);
    }

    fn kind(&self) -> Kind {
        let present = self.seen - self.missing;
        let numbers = self.integers + self.fractions;
        if present == 0 {
            Kind::Empty
        } else if numbers == present {
            if self.fractions == 0 {
                Kind::Integer
            } else {
                Kind::Number
            }
        } else if self.booleans == present {
            Kind::Boolean
        } else if self.texts == present {
            Kind::Text
        } else if self.nested == present {
            Kind::Nested
        } else {
            Kind::Mixed
        }
    }

    fn finish(mut self, rows: u64) -> Column {
        let kind = self.kind();
        // A key that some rows of a JSON Lines file do not have is missing
        // in those rows.
        let missing = self.missing + rows.saturating_sub(self.seen);
        let numbers = self.count > 0;
        let texts = self.texts > 0;

        let mut top: Vec<TopValue> = std::mem::take(&mut self.values)
            .into_values()
            .map(|(count, value)| TopValue { value, count })
            .collect();
        let distinct = if self.capped {
            DISTINCT_CAP as u64
        } else {
            top.len() as u64
        };
        top.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.value.cmp(&b.value)));
        top.truncate(TOP_VALUES);

        Column {
            name: self.name,
            kind,
            missing,
            distinct,
            distinct_capped: self.capped,
            min: numbers.then_some(self.min),
            max: numbers.then_some(self.max),
            mean: numbers.then_some(self.mean),
            std_dev: (self.count > 1).then(|| (self.spread / (self.count - 1) as f64).sqrt()),
            min_length: texts.then_some(self.min_length),
            max_length: texts.then_some(self.max_length),
            top,
        }
    }
}

fn hash_of(value: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    value.hash(&mut hasher);
    hasher.finish()
}

/// A value cut to what a table can show. The cut is marked.
fn shorten(value: &str) -> String {
    if value.chars().count() <= SHOWN_CHARS {
        return value.to_string();
    }
    let mut cut: String = value.chars().take(SHOWN_CHARS).collect();
    cut.push_str("...");
    cut
}

/// The kind of a cell of a CSV or TSV file, where everything is text.
fn read_cell(raw: &str) -> Cell<'_> {
    let value = raw.trim();
    if MISSING.iter().any(|m| value.eq_ignore_ascii_case(m)) {
        return Cell::Missing;
    }
    if let Ok(n) = value.parse::<i64>() {
        return Cell::Integer(n as f64);
    }
    if let Ok(x) = value.parse::<f64>() {
        if x.is_finite() {
            return if x.fract() == 0.0 && !value.contains(['.', 'e', 'E']) {
                Cell::Integer(x)
            } else {
                Cell::Fraction(x)
            };
        }
    }
    if value.eq_ignore_ascii_case("true") || value.eq_ignore_ascii_case("false") {
        return Cell::Boolean;
    }
    Cell::Text(value)
}

// -------------------------------------------------------------- the table

struct Table {
    columns: Vec<Gather>,
    rows: u64,
    preview: Vec<Vec<String>>,
    preview_rows: usize,
    seen_rows: HashSet<u64>,
    duplicates: u64,
    duplicates_known: bool,
    /// Rows of a CSV file with more or fewer fields than its header.
    ragged: u64,
    /// Lines of a JSON Lines file that are not objects.
    not_objects: u64,
}

impl Table {
    fn new(preview_rows: usize) -> Self {
        Self {
            columns: Vec::new(),
            rows: 0,
            preview: Vec::new(),
            preview_rows,
            seen_rows: HashSet::new(),
            duplicates: 0,
            duplicates_known: true,
            ragged: 0,
            not_objects: 0,
        }
    }

    /// Counts a row, and says whether it is an exact copy of an earlier one.
    fn count_row(&mut self, hash: u64) {
        self.rows += 1;
        if !self.duplicates_known {
            return;
        }
        if self.seen_rows.len() >= DUPLICATE_ROW_CAP {
            self.duplicates_known = false;
            self.seen_rows = HashSet::new();
        } else if !self.seen_rows.insert(hash) {
            self.duplicates += 1;
        }
    }

    fn finish(self, path: &Path, format: Format, size_bytes: u64) -> Profile {
        let rows = self.rows;
        let columns: Vec<Column> = self.columns.into_iter().map(|g| g.finish(rows)).collect();
        let duplicate_rows = self.duplicates_known.then_some(self.duplicates);
        let label_column = label_column(&columns);

        let mut findings = Vec::new();
        if self.ragged > 0 {
            findings.push(Finding {
                kind: "ragged",
                column: None,
                message: format!(
                    "{} a different number of fields than the header.",
                    count(self.ragged, "row has", "rows have")
                ),
            });
        }
        if self.not_objects > 0 {
            findings.push(Finding {
                kind: "not_objects",
                column: None,
                message: format!(
                    "{} not a JSON object and {} skipped.",
                    count(self.not_objects, "line is", "lines are"),
                    if self.not_objects == 1 { "was" } else { "were" }
                ),
            });
        }
        match duplicate_rows {
            Some(n) if n > 0 => findings.push(Finding {
                kind: "duplicates",
                column: None,
                message: format!(
                    "{} an exact copy of an earlier row ({}).",
                    count(n, "row is", "rows are"),
                    percent(n, rows)
                ),
            }),
            None => findings.push(Finding {
                kind: "duplicates_unknown",
                column: None,
                message: format!(
                    "Copies of rows were not counted: the file has more than {} rows.",
                    thousands(DUPLICATE_ROW_CAP as u64)
                ),
            }),
            _ => {}
        }
        for column in &columns {
            findings.extend(column_findings(column, rows));
        }
        if let Some(finding) = label_column
            .as_ref()
            .and_then(|name| columns.iter().find(|c| &c.name == name))
            .and_then(imbalance)
        {
            findings.push(finding);
        }

        Profile {
            schema: SCHEMA,
            path: path.display().to_string(),
            format,
            size_bytes,
            rows,
            columns,
            duplicate_rows,
            label_column,
            findings,
            preview: Preview { rows: self.preview },
        }
    }
}

fn column_findings(column: &Column, rows: u64) -> Vec<Finding> {
    let mut findings = Vec::new();
    let name = &column.name;
    let present = rows - column.missing.min(rows);
    let finding = |kind, message| Finding {
        kind,
        column: Some(name.clone()),
        message,
    };

    if column.kind == Kind::Empty && rows > 0 {
        findings.push(finding(
            "empty",
            format!("Column \"{name}\" has no value in any row."),
        ));
        return findings;
    }
    if rows > 0 && column.missing as f64 / rows as f64 >= MISSING_WORTH_SAYING {
        findings.push(finding(
            "missing",
            format!(
                "Column \"{name}\" has no value in {} of {} rows ({}).",
                thousands(column.missing),
                thousands(rows),
                percent(column.missing, rows)
            ),
        ));
    }
    if column.distinct == 1 && !column.distinct_capped && present > 1 {
        findings.push(finding(
            "constant",
            format!("Column \"{name}\" has the same value in every row that has one."),
        ));
    }
    if column.kind == Kind::Mixed {
        findings.push(finding(
            "mixed",
            format!(
                "Column \"{name}\" holds values of more than one kind, such as numbers and text."
            ),
        ));
    }
    findings
}

/// The column that looks like the labels: one with a usual name and few
/// enough different values to be classes.
fn label_column(columns: &[Column]) -> Option<String> {
    columns
        .iter()
        .find(|c| {
            LABEL_NAMES.contains(&c.name.to_ascii_lowercase().as_str())
                && matches!(c.kind, Kind::Integer | Kind::Boolean | Kind::Text)
                && !c.distinct_capped
                && (2..=MAX_CLASSES).contains(&c.distinct)
        })
        .map(|c| c.name.clone())
}

fn imbalance(column: &Column) -> Option<Finding> {
    // `top` holds the most frequent values only. With no more classes than
    // it can hold, its last entry is the rarest class.
    if column.distinct as usize > column.top.len() {
        return None;
    }
    let most = column.top.first()?;
    let least = column.top.last()?;
    if least.count == 0 || (most.count as f64 / least.count as f64) < IMBALANCE_WORTH_SAYING {
        return None;
    }
    Some(Finding {
        kind: "imbalance",
        column: Some(column.name.clone()),
        message: format!(
            "The classes in \"{}\" are far from balanced: \"{}\" has {} and \"{}\" has {}.",
            column.name,
            most.value,
            count(most.count, "row", "rows"),
            least.value,
            count(least.count, "row", "rows"),
        ),
    })
}

// ------------------------------------------------------------ CSV and TSV

fn read_delimited<R: Read>(
    mut reader: BufReader<R>,
    format: Format,
    header: bool,
    table: &mut Table,
) -> Result<()> {
    let delimiter = match format {
        Format::Tsv => b'\t',
        _ => sniff_delimiter(reader.fill_buf()?),
    };
    let mut csv = csv::ReaderBuilder::new()
        .delimiter(delimiter)
        .has_headers(false)
        .flexible(true)
        .from_reader(reader);

    let mut record = csv::ByteRecord::new();
    let mut first = true;
    while csv
        .read_byte_record(&mut record)
        .context("the file could not be read as a table")?
    {
        if first {
            first = false;
            let names: Vec<String> = if header {
                record
                    .iter()
                    .map(|f| String::from_utf8_lossy(f).trim().to_string())
                    .collect()
            } else {
                Vec::new()
            };
            table.columns = unique_names(names, record.len())
                .into_iter()
                .map(Gather::named)
                .collect();
            if header {
                continue;
            }
        }

        let width = table.columns.len();
        if record.len() != width {
            // A line with nothing on it is not a row.
            if record.len() == 1 && record.get(0).is_some_and(|f| f.is_empty()) {
                continue;
            }
            table.ragged += 1;
        }

        let mut hasher = DefaultHasher::new();
        let keep = table.preview.len() < table.preview_rows;
        let mut shown_row = Vec::with_capacity(if keep { width } else { 0 });
        for (i, column) in table.columns.iter_mut().enumerate() {
            let text = record
                .get(i)
                .map(String::from_utf8_lossy)
                .unwrap_or_default();
            text.hash(&mut hasher);
            column.add(read_cell(&text), text.trim());
            if keep {
                shown_row.push(shorten(&text));
            }
        }
        if keep {
            table.preview.push(shown_row);
        }
        table.count_row(hasher.finish());
    }
    Ok(())
}

/// The character that separates fields, from the first line: whichever of
/// the usual ones appears most outside quotes. A comma when none does.
pub(crate) fn sniff_delimiter(start: &[u8]) -> u8 {
    let line = start.split(|b| *b == b'\n').next().unwrap_or_default();
    let mut counts = [(b',', 0u32), (b';', 0), (b'\t', 0), (b'|', 0)];
    let mut quoted = false;
    for byte in line {
        if *byte == b'"' {
            quoted = !quoted;
        } else if !quoted {
            for (candidate, n) in counts.iter_mut() {
                if byte == candidate {
                    *n += 1;
                }
            }
        }
    }
    counts
        .iter()
        .max_by_key(|(candidate, n)| (*n, *candidate == b','))
        .filter(|(_, n)| *n > 0)
        .map(|(candidate, _)| *candidate)
        .unwrap_or(b',')
}

/// Column names that are all there and all different: an empty one becomes
/// "column 3", and a repeated one "name (2)".
pub(crate) fn unique_names(names: Vec<String>, width: usize) -> Vec<String> {
    let mut used: HashMap<String, u32> = HashMap::new();
    (0..width.max(names.len()))
        .map(|i| {
            let wanted = names
                .get(i)
                .filter(|n| !n.is_empty())
                .cloned()
                .unwrap_or_else(|| format!("column {}", i + 1));
            let times = used.entry(wanted.clone()).or_insert(0);
            *times += 1;
            if *times == 1 {
                wanted
            } else {
                format!("{wanted} ({times})")
            }
        })
        .collect()
}

// ---------------------------------------------------------------- Parquet

/// A Parquet file says what its columns are and what kind each value is,
/// so nothing is guessed from text here: see `super::pq`.
fn read_parquet(path: &Path, table: &mut Table) -> Result<()> {
    let file = ParquetFile::open(path)?;
    table.columns = unique_names(file.columns.clone(), file.columns.len())
        .into_iter()
        .map(Gather::named)
        .collect();
    file.rows_from(0, |row| {
        let mut hasher = DefaultHasher::new();
        let keep = table.preview.len() < table.preview_rows;
        let mut shown_row = Vec::with_capacity(if keep { row.len() } else { 0 });
        for (column, value) in table.columns.iter_mut().zip(&row) {
            let shown = value.shown().unwrap_or_default();
            shown.hash(&mut hasher);
            let cell = match value {
                Held::Missing => Cell::Missing,
                Held::Integer(x, _) => Cell::Integer(*x),
                Held::Fraction(x, _) => Cell::Fraction(*x),
                Held::Boolean(_) => Cell::Boolean,
                Held::Text(text) => Cell::Text(text),
                Held::Nested(_) => Cell::Nested,
            };
            column.add(cell, shown);
            if keep {
                shown_row.push(shorten(shown));
            }
        }
        if keep {
            table.preview.push(shown_row);
        }
        table.count_row(hasher.finish());
        Ok(true)
    })
}

// ------------------------------------------------------------- JSON Lines

fn read_json_lines<R: Read>(reader: BufReader<R>, table: &mut Table) -> Result<()> {
    let mut index: HashMap<String, usize> = HashMap::new();
    let mut rows: Vec<Vec<Option<String>>> = Vec::new();

    for line in reader.split(b'\n') {
        let line = line.context("the file could not be read")?;
        let text = String::from_utf8_lossy(&line);
        let text = text.trim();
        if text.is_empty() {
            continue;
        }
        let Ok(serde_json::Value::Object(object)) = serde_json::from_str::<serde_json::Value>(text)
        else {
            table.not_objects += 1;
            continue;
        };

        let keep = table.preview.len() + rows.len() < table.preview_rows;
        let mut shown_row: Vec<Option<String>> = Vec::new();
        for (key, value) in &object {
            let at = *index.entry(key.clone()).or_insert_with(|| {
                table.columns.push(Gather::named(key.clone()));
                table.columns.len() - 1
            });
            let shown = match value {
                serde_json::Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            let cell = match value {
                serde_json::Value::Null => Cell::Missing,
                serde_json::Value::Bool(_) => Cell::Boolean,
                serde_json::Value::Number(n) => match (n.as_i64(), n.as_f64()) {
                    (Some(i), _) => Cell::Integer(i as f64),
                    (None, Some(x)) if n.is_u64() => Cell::Integer(x),
                    (None, Some(x)) => Cell::Fraction(x),
                    (None, None) => Cell::Missing,
                },
                serde_json::Value::String(s) if s.is_empty() => Cell::Missing,
                serde_json::Value::String(s) => Cell::Text(s),
                serde_json::Value::Array(_) | serde_json::Value::Object(_) => Cell::Nested,
            };
            table.columns[at].add(cell, &shown);
            if keep {
                if shown_row.len() <= at {
                    shown_row.resize(at + 1, None);
                }
                shown_row[at] = Some(shorten(&shown));
            }
        }
        if keep {
            rows.push(shown_row);
        }
        table.count_row(hash_of(text));
    }

    // Columns appear as the file is read, so the rows kept for the preview
    // are only given their full width now.
    let width = table.columns.len();
    for mut row in rows {
        row.resize(width, None);
        table
            .preview
            .push(row.into_iter().map(Option::unwrap_or_default).collect());
    }
    Ok(())
}

// ---------------------------------------------------------------- wording

pub(crate) fn thousands(n: u64) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

fn count(n: u64, one: &str, many: &str) -> String {
    format!("{} {}", thousands(n), if n == 1 { one } else { many })
}

fn percent(part: u64, whole: u64) -> String {
    if whole == 0 {
        return "0%".into();
    }
    let share = part as f64 / whole as f64 * 100.0;
    if share > 0.0 && share < 0.1 {
        "under 0.1%".into()
    } else if share < 10.0 {
        format!("{share:.1}%")
    } else {
        format!("{share:.0}%")
    }
}

fn number(x: f64) -> String {
    if x.fract() == 0.0 && x.abs() < 1e15 {
        format!("{x:.0}")
    } else {
        let text = format!("{x:.4}");
        text.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// The summary as text, for a terminal.
pub fn to_text(profile: &Profile) -> String {
    let mut out = String::new();
    out.push_str(&format!("Dataset: {}\n", profile.path));
    out.push_str(&format!(
        "  {}, {} bytes, {}, {}\n\n",
        profile.format.label(),
        thousands(profile.size_bytes),
        count(profile.rows, "row", "rows"),
        count(profile.columns.len() as u64, "column", "columns"),
    ));

    let name_width = profile
        .columns
        .iter()
        .map(|c| c.name.chars().count())
        .max()
        .unwrap_or(6)
        .clamp(6, 28);
    out.push_str(&format!(
        "  {:<name_width$}  {:<8} {:>9} {:>9}  {}\n",
        "Column", "Kind", "Missing", "Distinct", "Values"
    ));
    for column in &profile.columns {
        let name: String = column.name.chars().take(name_width).collect();
        let distinct = if column.distinct_capped {
            format!("{}+", thousands(column.distinct))
        } else {
            thousands(column.distinct)
        };
        let values = match (column.min, column.max, column.mean) {
            (Some(min), Some(max), Some(mean)) => {
                format!("{} to {}, mean {}", number(min), number(max), number(mean))
            }
            _ => column
                .top
                .iter()
                .take(3)
                .map(|t| format!("{} ({})", t.value, thousands(t.count)))
                .collect::<Vec<_>>()
                .join(", "),
        };
        out.push_str(&format!(
            "  {:<name_width$}  {:<8} {:>9} {:>9}  {}\n",
            name,
            column.kind.label(),
            thousands(column.missing),
            distinct,
            values
        ));
    }

    if let Some(label) = &profile.label_column {
        out.push_str(&format!("\n  Labels appear to be in \"{label}\".\n"));
    }
    if profile.findings.is_empty() {
        out.push_str("\n  Nothing stood out.\n");
    } else {
        out.push_str("\n  Worth a look:\n");
        for finding in &profile.findings {
            out.push_str(&format!("    {}\n", finding.message));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn summarise(name: &str, content: &str) -> Profile {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(name);
        std::fs::write(&path, content).unwrap();
        profile(&path, 50, true).unwrap()
    }

    fn column<'a>(profile: &'a Profile, name: &str) -> &'a Column {
        profile.columns.iter().find(|c| c.name == name).unwrap()
    }

    fn kinds(profile: &Profile) -> Vec<&'static str> {
        profile.findings.iter().map(|f| f.kind).collect()
    }

    #[test]
    fn a_csv_file_is_counted_and_typed() {
        let p = summarise(
            "data.csv",
            "id,score,name,ok\n1,0.5,ann,true\n2,1.5,bob,false\n3,,cat,true\n",
        );
        assert_eq!(p.format, Format::Csv);
        assert_eq!(p.rows, 3);
        assert_eq!(p.columns.len(), 4);
        assert_eq!(column(&p, "id").kind, Kind::Integer);
        assert_eq!(column(&p, "score").kind, Kind::Number);
        assert_eq!(column(&p, "name").kind, Kind::Text);
        assert_eq!(column(&p, "ok").kind, Kind::Boolean);
        assert_eq!(column(&p, "score").missing, 1);
        assert_eq!(column(&p, "id").min, Some(1.0));
        assert_eq!(column(&p, "id").max, Some(3.0));
        assert_eq!(column(&p, "id").mean, Some(2.0));
        assert_eq!(column(&p, "id").std_dev, Some(1.0));
        assert_eq!(column(&p, "name").min_length, Some(3));
        assert_eq!(p.duplicate_rows, Some(0));
        assert_eq!(p.preview.rows.len(), 3);
        assert_eq!(p.preview.rows[0], vec!["1", "0.5", "ann", "true"]);
    }

    #[test]
    fn the_usual_ways_of_writing_nothing_count_as_missing() {
        let p = summarise("m.csv", "a\n1\n\"\"\nNA\nn/a\nNaN\nnull\nNone\n2\n");
        assert_eq!(p.rows, 8);
        assert_eq!(column(&p, "a").missing, 6);
        assert_eq!(column(&p, "a").kind, Kind::Integer);
        assert!(kinds(&p).contains(&"missing"));
    }

    #[test]
    fn quoted_fields_keep_their_commas_and_line_breaks() {
        let p = summarise(
            "q.csv",
            "text,label\n\"hello, world\",pos\n\"two\nlines\",neg\n",
        );
        assert_eq!(p.rows, 2);
        assert_eq!(p.preview.rows[0][0], "hello, world");
        assert_eq!(p.preview.rows[1][0], "two\nlines");
        assert_eq!(p.label_column.as_deref(), Some("label"));
    }

    #[test]
    fn the_separator_is_found_from_the_first_line() {
        assert_eq!(summarise("s.csv", "a;b;c\n1;2;3\n").columns.len(), 3);
        assert_eq!(summarise("p.csv", "a|b\n1|2\n").columns.len(), 2);
        assert_eq!(summarise("t.tsv", "a\tb\n1,5\t2\n").columns.len(), 2);
        // A comma inside quotes does not make it a comma file.
        assert_eq!(summarise("x.csv", "\"a,b\";c\n1;2\n").columns.len(), 2);
        assert_eq!(sniff_delimiter(b"single\n"), b',');
    }

    #[test]
    fn copies_of_rows_are_counted() {
        let p = summarise("d.csv", "a,b\n1,x\n2,y\n1,x\n1,x\n");
        assert_eq!(p.duplicate_rows, Some(2));
        assert!(kinds(&p).contains(&"duplicates"));
        let message = &p
            .findings
            .iter()
            .find(|f| f.kind == "duplicates")
            .unwrap()
            .message;
        assert_eq!(message, "2 rows are an exact copy of an earlier row (50%).");
    }

    #[test]
    fn the_most_frequent_values_come_first() {
        let p = summarise("v.csv", "label\ncat\ndog\ncat\nbird\ncat\ndog\n");
        let top = &column(&p, "label").top;
        assert_eq!(
            top[0],
            TopValue {
                value: "cat".into(),
                count: 3
            }
        );
        assert_eq!(
            top[1],
            TopValue {
                value: "dog".into(),
                count: 2
            }
        );
        assert_eq!(
            top[2],
            TopValue {
                value: "bird".into(),
                count: 1
            }
        );
        assert_eq!(column(&p, "label").distinct, 3);
        assert!(!kinds(&p).contains(&"imbalance"));
    }

    #[test]
    fn classes_far_from_balanced_are_pointed_out() {
        let mut content = String::from("text,label\n");
        for i in 0..40 {
            content.push_str(&format!("row {i},spam\n"));
        }
        content.push_str("one,ham\ntwo,ham\n");
        let p = summarise("i.csv", &content);
        let finding = p.findings.iter().find(|f| f.kind == "imbalance").unwrap();
        assert_eq!(
            finding.message,
            "The classes in \"label\" are far from balanced: \"spam\" has 40 rows and \"ham\" has 2 rows."
        );
    }

    #[test]
    fn a_column_of_one_value_and_an_empty_one_are_pointed_out() {
        let p = summarise("c.csv", "a,b,c\n1,x,\n2,x,\n3,x,\n");
        let found = kinds(&p);
        assert!(found.contains(&"constant"));
        assert!(found.contains(&"empty"));
        assert_eq!(column(&p, "c").kind, Kind::Empty);
    }

    #[test]
    fn numbers_and_text_in_one_column_are_called_mixed() {
        let p = summarise("x.csv", "age\n31\n42\nunknown\n");
        assert_eq!(column(&p, "age").kind, Kind::Mixed);
        assert!(kinds(&p).contains(&"mixed"));
        // The numbers that are there are still described.
        assert_eq!(column(&p, "age").max, Some(42.0));
    }

    #[test]
    fn rows_of_the_wrong_width_are_counted_not_fatal() {
        let p = summarise("r.csv", "a,b\n1,2\n3\n4,5,6\n");
        assert_eq!(p.rows, 3);
        assert_eq!(column(&p, "b").missing, 1);
        let finding = p.findings.iter().find(|f| f.kind == "ragged").unwrap();
        assert_eq!(
            finding.message,
            "2 rows have a different number of fields than the header."
        );
    }

    #[test]
    fn header_names_are_made_whole_and_different() {
        let p = summarise("h.csv", "a,,a\n1,2,3\n");
        let names: Vec<&str> = p.columns.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(names, ["a", "column 2", "a (2)"]);
    }

    #[test]
    fn a_file_without_a_header_gets_numbered_columns() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("n.csv");
        std::fs::write(&path, "1,2\n3,4\n").unwrap();
        let p = profile(&path, 50, false).unwrap();
        assert_eq!(p.rows, 2);
        assert_eq!(p.columns[0].name, "column 1");
        assert_eq!(p.columns[1].max, Some(4.0));
    }

    #[test]
    fn json_lines_are_read_with_their_own_types() {
        let p = summarise(
            "d.jsonl",
            concat!(
                "{\"text\": \"good\", \"label\": 1, \"score\": 0.9, \"tags\": [\"a\"]}\n",
                "\n",
                "{\"text\": \"bad\", \"label\": 0, \"extra\": null}\n",
                "not json\n",
                "[1, 2]\n",
                "{\"text\": \"12\", \"label\": 1, \"score\": 0.1}\n",
            ),
        );
        assert_eq!(p.format, Format::Jsonl);
        assert_eq!(p.rows, 3);
        // A number in quotes is text: the file said so.
        assert_eq!(column(&p, "text").kind, Kind::Text);
        assert_eq!(column(&p, "label").kind, Kind::Integer);
        assert_eq!(column(&p, "score").kind, Kind::Number);
        assert_eq!(column(&p, "tags").kind, Kind::Nested);
        // A key that a row does not have is missing in that row.
        assert_eq!(column(&p, "score").missing, 1);
        assert_eq!(column(&p, "tags").missing, 2);
        assert_eq!(column(&p, "extra").kind, Kind::Empty);
        assert_eq!(p.label_column.as_deref(), Some("label"));
        let finding = p.findings.iter().find(|f| f.kind == "not_objects").unwrap();
        assert_eq!(
            finding.message,
            "2 lines are not a JSON object and were skipped."
        );
        // The preview has one cell for every column, in column order.
        assert_eq!(p.preview.rows.len(), 3);
        assert!(p.preview.rows.iter().all(|r| r.len() == p.columns.len()));
        let text_at = p.columns.iter().position(|c| c.name == "text").unwrap();
        assert_eq!(p.preview.rows[1][text_at], "bad");
        let score_at = p.columns.iter().position(|c| c.name == "score").unwrap();
        assert_eq!(p.preview.rows[1][score_at], "");
    }

    #[test]
    fn too_many_different_values_are_reported_as_at_least() {
        let mut content = String::from("id\n");
        for i in 0..(DISTINCT_CAP + 500) {
            content.push_str(&format!("{i}\n"));
        }
        let p = summarise("big.csv", &content);
        let id = column(&p, "id");
        assert!(id.distinct_capped);
        assert_eq!(id.distinct, DISTINCT_CAP as u64);
        assert!(id.top.is_empty());
        assert_eq!(p.rows, (DISTINCT_CAP + 500) as u64);
        assert_eq!(id.max, Some((DISTINCT_CAP + 499) as f64));
    }

    #[test]
    fn long_values_are_cut_for_showing_and_the_cut_is_marked() {
        let long = "x".repeat(SHOWN_CHARS + 40);
        let p = summarise("l.csv", &format!("text\n{long}\n"));
        let shown = &p.preview.rows[0][0];
        assert_eq!(shown.chars().count(), SHOWN_CHARS + 3);
        assert!(shown.ends_with("..."));
        assert_eq!(
            column(&p, "text").max_length,
            Some((SHOWN_CHARS + 40) as u64)
        );
    }

    #[test]
    fn the_preview_stops_at_the_number_asked_for() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("p.csv");
        std::fs::write(&path, "a\n1\n2\n3\n4\n5\n").unwrap();
        let p = profile(&path, 2, true).unwrap();
        assert_eq!(p.rows, 5);
        assert_eq!(p.preview.rows.len(), 2);
    }

    #[test]
    fn bytes_that_are_not_utf8_do_not_stop_the_reading() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("b.csv");
        std::fs::write(&path, b"name\ncaf\xe9\nok\n").unwrap();
        let p = profile(&path, 50, true).unwrap();
        assert_eq!(p.rows, 2);
        assert_eq!(column(&p, "name").kind, Kind::Text);
    }

    #[test]
    fn an_empty_file_is_an_empty_table() {
        let p = summarise("e.csv", "");
        assert_eq!(p.rows, 0);
        assert!(p.columns.is_empty());
        assert!(p.findings.is_empty());
        let h = summarise("h.csv", "a,b\n");
        assert_eq!(h.rows, 0);
        assert_eq!(h.columns.len(), 2);
        assert!(h.findings.is_empty());
    }

    #[test]
    fn a_file_this_cannot_read_is_refused_with_what_it_can() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.xlsx");
        std::fs::write(&path, b"PK").unwrap();
        let error = profile(&path, 50, true).unwrap_err().to_string();
        assert!(error.contains(".csv, .tsv, .jsonl"), "{error}");
        assert!(error.contains(".parquet"), "{error}");

        // A file that is called Parquet and is not.
        let path = dir.path().join("data.parquet");
        std::fs::write(&path, b"PAR1").unwrap();
        let error = profile(&path, 50, true).unwrap_err().to_string();
        assert!(
            error.contains("could not be read as a Parquet file"),
            "{error}"
        );
    }

    #[test]
    fn a_parquet_file_is_summarised_by_what_it_says_its_values_are() {
        use crate::datasets::pq::testing::{numbered, write};
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("table.parquet");
        write(
            &path,
            &numbered(200),
            64,
            parquet::basic::Compression::SNAPPY,
        );
        let profile = profile(&path, 5, true).unwrap();
        assert_eq!(profile.format, Format::Parquet);
        assert_eq!(profile.rows, 200);
        let column_kinds: Vec<&str> = profile.columns.iter().map(|c| c.kind.label()).collect();
        assert_eq!(column_kinds, ["integer", "number", "text", "boolean"]);
        // Three of the columns lack enough values to be worth saying.
        assert_eq!(kinds(&profile), ["missing", "missing", "missing"]);
        assert_eq!(profile.preview.rows.len(), 5);
        assert_eq!(profile.preview.rows[1], ["1", "0.5", "dog", "false"]);
        assert_eq!(profile.duplicate_rows, Some(0));

        let id = column(&profile, "id");
        assert_eq!(
            (id.missing, id.distinct, id.min, id.max),
            (0, 200, Some(0.0), Some(199.0))
        );
        // Every seventh score, every fifth label and every eleventh check
        // is left out of the file.
        let score = column(&profile, "score");
        assert_eq!(score.missing, 29);
        // Row 199 is one of those without a score.
        assert_eq!(score.max, Some(99.0));
        let label = column(&profile, "label");
        assert_eq!(label.missing, 40);
        assert_eq!(label.distinct, 2);
        assert_eq!(label.top[0].value, "cat");
        assert_eq!(column(&profile, "checked").missing, 19);
        assert_eq!(profile.label_column.as_deref(), Some("label"));
        assert!(to_text(&profile).contains("Parquet"));
    }

    #[test]
    fn the_json_is_what_other_programs_rely_on() {
        let p = summarise("j.csv", "x,label\n1,a\n2,b\n");
        let json: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&p).unwrap()).unwrap();
        assert_eq!(json["schema"], 1);
        assert_eq!(json["format"], "csv");
        assert_eq!(json["rows"], 2);
        assert_eq!(json["columns"][0]["name"], "x");
        assert_eq!(json["columns"][0]["kind"], "integer");
        assert_eq!(json["columns"][0]["mean"], 1.5);
        assert_eq!(json["columns"][1]["top"][0]["count"], 1);
        assert_eq!(json["duplicate_rows"], 0);
        assert_eq!(json["label_column"], "label");
        assert_eq!(json["preview"]["rows"][1][1], "b");
    }

    #[test]
    fn the_text_summary_names_every_column_and_finding() {
        let p = summarise("t.csv", "id,label\n1,a\n1,a\n2,b\n");
        let text = to_text(&p);
        assert!(text.contains("3 rows, 2 columns"));
        assert!(text.contains("label"));
        assert!(text.contains("1 row is an exact copy of an earlier row (33%)."));
        assert!(text.contains("Labels appear to be in \"label\"."));
    }

    #[test]
    fn wording_helpers() {
        assert_eq!(thousands(1234567), "1,234,567");
        assert_eq!(thousands(999), "999");
        assert_eq!(percent(1, 3), "33%");
        assert_eq!(percent(1, 20), "5.0%");
        assert_eq!(percent(1, 100000), "under 0.1%");
        assert_eq!(number(2.0), "2");
        assert_eq!(number(0.123456), "0.1235");
    }
}
