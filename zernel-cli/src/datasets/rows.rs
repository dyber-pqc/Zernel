// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! The rows of a dataset, a page at a time.
//!
//! `zernel data profile` says what a table holds. This gives the table
//! itself, some rows at a time, for a grid to show: `zernel data rows`.
//! The JSON is a contract, as that of the summary is: `schema` goes up
//! when a field is removed or changes meaning.
//!
//! A Parquet file is entered at the group of rows the page starts in. A
//! CSV, TSV or JSON Lines file has no such way in: it is read from its
//! first line to the page, so a page far down a large file takes as long
//! as reading the file that far. For the same reason the number of rows
//! of such a file is known only once a page has reached its end.

use super::pq::ParquetFile;
use super::profile::{sniff_delimiter, unique_names, Format};
use anyhow::{Context, Result};
use serde::Serialize;
use std::collections::HashMap;
use std::io::{BufRead, BufReader};
use std::path::Path;

pub const SCHEMA: u32 = 1;
/// Rows on a page unless another number is asked for.
pub const DEFAULT_COUNT: usize = 100;
/// The most rows one page holds.
pub const MAX_COUNT: usize = 1000;
/// Characters of a value that are given. The cut is marked.
const SHOWN_CHARS: usize = 400;

#[derive(Debug, Serialize)]
pub struct Page {
    pub schema: u32,
    pub path: String,
    pub format: Format,
    pub columns: Vec<String>,
    /// The number of the first row of the page. The first row of the
    /// file is 0.
    pub from: u64,
    /// One list for each row, one value for each column: the value as
    /// text, or null where the row has none.
    pub rows: Vec<Vec<Option<String>>>,
    /// How many rows the file has, where that is known without reading
    /// all of it: always for Parquet, and for the others once a page has
    /// reached the end of the file.
    pub total: Option<u64>,
    /// Whether there are rows after this page.
    pub more: bool,
}

/// A value cut to what a cell can show. The cut is marked.
fn cut(value: &str) -> String {
    if value.chars().count() <= SHOWN_CHARS {
        return value.to_string();
    }
    let mut cut: String = value.chars().take(SHOWN_CHARS).collect();
    cut.push_str("...");
    cut
}

/// The rows `from` to `from + count` of the file, fewer where it ends.
pub fn page(path: &Path, from: u64, count: usize, header: bool) -> Result<Page> {
    let format = Format::of(path).ok_or_else(|| {
        anyhow::anyhow!(
            "{} is not a kind of file this reads. It reads .csv, .tsv, .jsonl, .ndjson and .parquet.",
            path.display()
        )
    })?;
    let count = count.clamp(1, MAX_COUNT);
    let (columns, rows, total, more) = match format {
        Format::Csv | Format::Tsv => delimited(path, format, from, count, header)?,
        Format::Jsonl => json_lines(path, from, count)?,
        Format::Parquet => parquet(path, from, count)?,
    };
    Ok(Page {
        schema: SCHEMA,
        path: path.display().to_string(),
        format,
        columns,
        from,
        rows,
        total,
        more,
    })
}

type Found = (Vec<String>, Vec<Vec<Option<String>>>, Option<u64>, bool);

fn open(path: &Path) -> Result<BufReader<std::fs::File>> {
    let file =
        std::fs::File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    Ok(BufReader::with_capacity(1 << 20, file))
}

fn delimited(path: &Path, format: Format, from: u64, count: usize, header: bool) -> Result<Found> {
    let mut reader = open(path)?;
    let delimiter = match format {
        Format::Tsv => b'\t',
        _ => sniff_delimiter(reader.fill_buf()?),
    };
    let mut csv = csv::ReaderBuilder::new()
        .delimiter(delimiter)
        .has_headers(false)
        .flexible(true)
        .from_reader(reader);

    let mut columns: Vec<String> = Vec::new();
    let mut rows = Vec::new();
    let mut record = csv::ByteRecord::new();
    let mut first = true;
    let mut at = 0u64;
    let mut more = false;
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
            columns = unique_names(names, record.len());
            if header {
                continue;
            }
        }
        // A line with nothing on it is not a row, here as in the summary.
        if record.len() != columns.len()
            && record.len() == 1
            && record.get(0).is_some_and(|f| f.is_empty())
        {
            continue;
        }
        if at < from {
            at += 1;
            continue;
        }
        if rows.len() == count {
            more = true;
            break;
        }
        rows.push(
            (0..columns.len())
                .map(|i| {
                    record
                        .get(i)
                        .map(String::from_utf8_lossy)
                        .filter(|text| !text.is_empty())
                        .map(|text| cut(&text))
                })
                .collect(),
        );
        at += 1;
    }
    // Without a row after the page the file has been read to its end, and
    // the rows have been counted on the way.
    Ok((columns, rows, (!more).then_some(at), more))
}

fn json_lines(path: &Path, from: u64, count: usize) -> Result<Found> {
    let reader = open(path)?;
    // Columns appear as the file is read: the keys of every object up to
    // the end of the page, in the order they first came up. A page further
    // down can have more columns, never other ones in the same places.
    let mut index: HashMap<String, usize> = HashMap::new();
    let mut columns: Vec<String> = Vec::new();
    let mut rows: Vec<Vec<Option<String>>> = Vec::new();
    let mut at = 0u64;
    let mut more = false;
    for line in reader.split(b'\n') {
        let line = line.context("the file could not be read")?;
        let text = String::from_utf8_lossy(&line);
        let text = text.trim();
        if text.is_empty() {
            continue;
        }
        // A line that is not an object is not a row, here as in the summary.
        let Ok(serde_json::Value::Object(object)) = serde_json::from_str::<serde_json::Value>(text)
        else {
            continue;
        };
        if at >= from && rows.len() == count {
            more = true;
            break;
        }
        let mut row: Vec<Option<String>> = Vec::new();
        for (key, value) in &object {
            let place = *index.entry(key.clone()).or_insert_with(|| {
                columns.push(key.clone());
                columns.len() - 1
            });
            if at < from {
                continue;
            }
            if row.len() <= place {
                row.resize(place + 1, None);
            }
            row[place] = match value {
                serde_json::Value::Null => None,
                serde_json::Value::String(s) if s.is_empty() => None,
                serde_json::Value::String(s) => Some(cut(s)),
                other => Some(cut(&other.to_string())),
            };
        }
        if at >= from {
            rows.push(row);
        }
        at += 1;
    }
    for row in &mut rows {
        row.resize(columns.len(), None);
    }
    Ok((columns, rows, (!more).then_some(at), more))
}

fn parquet(path: &Path, from: u64, count: usize) -> Result<Found> {
    let file = ParquetFile::open(path)?;
    let mut rows = Vec::new();
    file.rows_from(from, |row| {
        if rows.len() == count {
            return Ok(false);
        }
        rows.push(row.iter().map(|value| value.shown().map(cut)).collect());
        Ok(rows.len() < count)
    })?;
    let more = from.saturating_add(rows.len() as u64) < file.rows;
    Ok((file.columns.clone(), rows, Some(file.rows), more))
}

/// The page for a terminal: the names of the columns, then the rows, tab
/// between the values, and a line that says which rows these are.
pub fn to_text(page: &Page) -> String {
    let mut out = String::new();
    out.push_str(&page.columns.join("\t"));
    out.push('\n');
    for row in &page.rows {
        let cells: Vec<&str> = row
            .iter()
            .map(|cell| cell.as_deref().unwrap_or(""))
            .collect();
        out.push_str(&cells.join("\t").replace('\n', " "));
        out.push('\n');
    }
    out.push_str(&in_words(page));
    out.push('\n');
    out
}

/// Which rows a page holds, counted from 1 as people count.
pub fn in_words(page: &Page) -> String {
    let thousands = super::profile::thousands;
    if page.rows.is_empty() {
        return match page.total {
            Some(0) => "The file has no rows.".to_string(),
            Some(total) => format!(
                "There is no row {}: the file has {} rows.",
                thousands(page.from + 1),
                thousands(total)
            ),
            None => format!("There is no row {}.", thousands(page.from + 1)),
        };
    }
    let first = page.from + 1;
    let last = page.from + page.rows.len() as u64;
    match page.total {
        Some(total) => format!(
            "Rows {} to {} of {}.",
            thousands(first),
            thousands(last),
            thousands(total)
        ),
        None => format!(
            "Rows {} to {}. There are more.",
            thousands(first),
            thousands(last)
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::datasets::pq::testing::{numbered, write as write_parquet};
    use parquet::basic::Compression;

    fn file(dir: &Path, name: &str, content: &str) -> std::path::PathBuf {
        let path = dir.join(name);
        std::fs::write(&path, content).unwrap();
        path
    }

    fn cell(page: &Page, row: usize, column: &str) -> Option<String> {
        let at = page.columns.iter().position(|c| c == column).unwrap();
        page.rows[row][at].clone()
    }

    #[test]
    fn a_csv_file_is_paged_from_its_header_on() {
        let tmp = tempfile::tempdir().unwrap();
        let mut content = String::from("id,name,note\n");
        for i in 0..25 {
            content.push_str(&format!("{i},row {i},\n"));
        }
        let path = file(tmp.path(), "t.csv", &content);

        let first = page(&path, 0, 10, true).unwrap();
        assert_eq!(first.schema, 1);
        assert_eq!(first.columns, ["id", "name", "note"]);
        assert_eq!(first.rows.len(), 10);
        assert_eq!(cell(&first, 0, "id").as_deref(), Some("0"));
        assert_eq!(cell(&first, 9, "name").as_deref(), Some("row 9"));
        assert_eq!(cell(&first, 0, "note"), None, "an empty field has no value");
        assert!(first.more);
        assert_eq!(first.total, None, "not known before the end is reached");
        assert_eq!(in_words(&first), "Rows 1 to 10. There are more.");

        let last = page(&path, 20, 10, true).unwrap();
        assert_eq!(last.rows.len(), 5);
        assert_eq!(cell(&last, 4, "id").as_deref(), Some("24"));
        assert!(!last.more);
        assert_eq!(last.total, Some(25));
        assert_eq!(in_words(&last), "Rows 21 to 25 of 25.");

        // A page that ends exactly at the end of the file knows it.
        let exact = page(&path, 15, 10, true).unwrap();
        assert_eq!(exact.rows.len(), 10);
        assert!(!exact.more);
        assert_eq!(exact.total, Some(25));

        let beyond = page(&path, 400, 10, true).unwrap();
        assert!(beyond.rows.is_empty());
        assert_eq!(beyond.total, Some(25));
        assert_eq!(
            in_words(&beyond),
            "There is no row 401: the file has 25 rows."
        );
    }

    #[test]
    fn a_table_without_a_header_and_with_odd_rows_is_paged_too() {
        let tmp = tempfile::tempdir().unwrap();
        let path = file(
            tmp.path(),
            "t.tsv",
            "1\ta\n\n2\tb\textra\n3\n\"4\"\t\"two\nlines\"\n",
        );
        let all = page(&path, 0, 100, false).unwrap();
        assert_eq!(all.columns, ["column 1", "column 2"]);
        assert_eq!(all.rows.len(), 4, "the empty line is not a row");
        assert_eq!(all.rows[1], [Some("2".into()), Some("b".into())]);
        assert_eq!(all.rows[2], [Some("3".into()), None]);
        assert_eq!(all.rows[3][1].as_deref(), Some("two\nlines"));
        assert_eq!(all.total, Some(4));
        assert!(to_text(&all).contains("4\ttwo lines\n"));
    }

    #[test]
    fn json_lines_get_a_column_for_every_key_up_to_the_page() {
        let tmp = tempfile::tempdir().unwrap();
        let path = file(
            tmp.path(),
            "t.jsonl",
            "{\"text\":\"a\",\"label\":1}\nnot json\n{\"text\":\"\",\"label\":null,\"tags\":[\"x\"]}\n{\"text\":\"c\",\"score\":0.5}\n",
        );
        let first = page(&path, 0, 2, true).unwrap();
        assert_eq!(first.columns, ["label", "text", "tags"]);
        assert_eq!(first.rows.len(), 2);
        assert_eq!(first.rows[0], [Some("1".into()), Some("a".into()), None]);
        assert_eq!(first.rows[1], [None, None, Some("[\"x\"]".into())]);
        assert!(first.more);

        // The columns of the rows before stay where they were.
        let second = page(&path, 2, 2, true).unwrap();
        assert_eq!(second.columns, ["label", "text", "tags", "score"]);
        assert_eq!(
            second.rows,
            [[None, Some("c".into()), None, Some("0.5".into())]]
        );
        assert_eq!(
            second.total,
            Some(3),
            "a line that is not an object is not a row"
        );
    }

    #[test]
    fn a_parquet_file_knows_its_rows_and_is_entered_anywhere() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("t.parquet");
        write_parquet(&path, &numbered(95), 10, Compression::SNAPPY);

        let first = page(&path, 0, 20, true).unwrap();
        assert_eq!(first.format, Format::Parquet);
        assert_eq!(first.columns, ["id", "score", "label", "checked"]);
        assert_eq!(first.rows.len(), 20);
        assert_eq!(first.total, Some(95));
        assert!(first.more);
        assert_eq!(cell(&first, 1, "score").as_deref(), Some("0.5"));
        assert_eq!(cell(&first, 3, "score"), None);
        assert_eq!(cell(&first, 1, "label").as_deref(), Some("dog"));
        assert_eq!(in_words(&first), "Rows 1 to 20 of 95.");

        let last = page(&path, 87, 20, true).unwrap();
        assert_eq!(last.rows.len(), 8);
        assert_eq!(cell(&last, 0, "id").as_deref(), Some("87"));
        assert_eq!(cell(&last, 7, "id").as_deref(), Some("94"));
        assert!(!last.more);

        let beyond = page(&path, 95, 20, true).unwrap();
        assert!(beyond.rows.is_empty());
        assert_eq!(
            in_words(&beyond),
            "There is no row 96: the file has 95 rows."
        );
    }

    #[test]
    fn a_page_has_its_limits_and_long_values_are_cut() {
        let tmp = tempfile::tempdir().unwrap();
        let long = "x".repeat(SHOWN_CHARS + 50);
        let mut content = String::from("text\n");
        content.push_str(&format!("{long}\n"));
        for i in 0..(MAX_COUNT + 10) {
            content.push_str(&format!("{i}\n"));
        }
        let path = file(tmp.path(), "t.csv", &content);
        let most = page(&path, 0, 1_000_000, true).unwrap();
        assert_eq!(most.rows.len(), MAX_COUNT);
        assert!(most.more);
        let shown = most.rows[0][0].as_ref().unwrap();
        assert_eq!(shown.chars().count(), SHOWN_CHARS + 3);
        assert!(shown.ends_with("..."));
        // Asking for none still gives one.
        assert_eq!(page(&path, 0, 0, true).unwrap().rows.len(), 1);
    }

    #[test]
    fn what_cannot_be_read_is_refused_in_words() {
        let tmp = tempfile::tempdir().unwrap();
        let path = file(tmp.path(), "t.xlsx", "x");
        let error = page(&path, 0, 10, true).unwrap_err().to_string();
        assert!(
            error.contains(".csv, .tsv, .jsonl, .ndjson and .parquet"),
            "{error}"
        );
        assert!(page(&tmp.path().join("gone.csv"), 0, 10, true).is_err());
    }

    #[test]
    fn the_json_is_what_other_programs_rely_on() {
        let tmp = tempfile::tempdir().unwrap();
        let path = file(tmp.path(), "t.csv", "a,b\n1,\n");
        let json: serde_json::Value = serde_json::from_str(
            &serde_json::to_string(&page(&path, 0, 10, true).unwrap()).unwrap(),
        )
        .unwrap();
        assert_eq!(json["schema"], 1);
        assert_eq!(json["format"], "csv");
        assert_eq!(json["columns"][1], "b");
        assert_eq!(json["from"], 0);
        assert_eq!(json["rows"][0][0], "1");
        assert!(json["rows"][0][1].is_null());
        assert_eq!(json["total"], 1);
        assert_eq!(json["more"], false);
    }
}
