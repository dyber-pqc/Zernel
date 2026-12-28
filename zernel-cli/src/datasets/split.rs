// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! Cutting a table of data into parts: train, validation and test, or a
//! number of shards.
//!
//! The file that is split is only read. Every part is a new file, written
//! beside it or into a folder of the caller's choosing, and an existing
//! file is not replaced unless that is asked for. A row goes to a part
//! byte for byte as it stands in the file, rows keep their order within a
//! part, and the header row is repeated at the top of every part.
//!
//! The file is read twice, once to count the rows and once to copy them,
//! so its size is not bounded by memory: what is kept is one small number
//! per row.

use super::profile::{sniff_delimiter, Format};
use anyhow::{bail, Context, Result};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

/// The most shards one file is cut into: every shard is an open file
/// while the rows are dealt out.
pub const MAX_SHARDS: u32 = 512;

/// One file that was written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Part {
    /// "train", "val", "test" or "shard-0003".
    pub name: String,
    pub path: PathBuf,
    pub rows: u64,
}

/// Where the parts go and how the file is read.
#[derive(Debug, Clone, Default)]
pub struct Target {
    /// The folder for the parts. `None`: beside the file.
    pub out: Option<PathBuf>,
    /// Replace parts that exist.
    pub force: bool,
    /// The first line of a CSV or TSV file is data, not column names.
    pub no_header: bool,
}

/// A small generator of numbers that depends only on its seed
/// (SplitMix64), so that a split can be repeated on any machine.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A number from 0 up to, not including, `n`, each as likely as the
    /// others. `n` is not 0.
    fn below(&mut self, n: u64) -> u64 {
        // Numbers past the last whole multiple of n would favour the low
        // remainders, so they are drawn again.
        let limit = u64::MAX - (u64::MAX % n + 1) % n;
        loop {
            let x = self.next();
            if x <= limit {
                return x % n;
            }
        }
    }

    fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = self.below(i as u64 + 1) as usize;
            items.swap(i, j);
        }
    }
}

/// How many rows go to train, validation and test. Validation takes what
/// is left when nothing is meant for test.
fn sizes(rows: u64, train: f64, val: f64) -> Result<(u64, u64, u64)> {
    if !(train.is_finite() && val.is_finite()) || train <= 0.0 || val < 0.0 {
        bail!("--train must be more than 0 and --val cannot be negative");
    }
    if train + val > 1.0 + 1e-9 {
        bail!("--train and --val together are more than 1: nothing is left for the test part");
    }
    let test_share = (1.0 - train - val).max(0.0);
    let n_train = ((rows as f64 * train).round() as u64).min(rows);
    let left = rows - n_train;
    let n_val = if test_share < 1e-9 {
        left
    } else {
        ((rows as f64 * val).round() as u64).min(left)
    };
    Ok((n_train, n_val, left - n_val))
}

/// Splits a file into train, validation and test parts. `train` and `val`
/// are shares of the rows; the test part is what is left. Which row goes
/// where depends only on `seed` and the number of rows.
pub fn split(path: &Path, train: f64, val: f64, seed: u64, target: &Target) -> Result<Vec<Part>> {
    let format = format_of(path)?;
    // Refuse bad shares before the file is read.
    sizes(0, train, val)?;
    let rows = count_rows(path, format, target)?;
    if rows == 0 {
        bail!("{} has no rows to split", path.display());
    }
    let (n_train, n_val, n_test) = sizes(rows, train, val)?;

    let mut names = vec!["train".to_string()];
    let mut assignment: Vec<u16> = vec![0; n_train as usize];
    if val > 0.0 {
        names.push("val".into());
        assignment.extend(std::iter::repeat_n(1u16, n_val as usize));
    }
    if n_test > 0 || (1.0 - train - val) >= 1e-9 {
        let index = names.len() as u16;
        names.push("test".into());
        assignment.extend(std::iter::repeat_n(index, n_test as usize));
    }
    debug_assert_eq!(assignment.len() as u64, rows);
    SplitMix64(seed).shuffle(&mut assignment);

    write_parts(path, format, &names, &assignment, target)
}

/// Deals the rows of a file out to `shards` files of equal size, give or
/// take one row. Without a seed, row by row in turn. With one, in an
/// order that depends only on the seed and the number of rows.
pub fn shard(path: &Path, shards: u32, seed: Option<u64>, target: &Target) -> Result<Vec<Part>> {
    let format = format_of(path)?;
    if shards == 0 {
        bail!("--shards must be at least 1");
    }
    if shards > MAX_SHARDS {
        bail!("--shards can be at most {MAX_SHARDS}");
    }
    let rows = count_rows(path, format, target)?;
    if rows == 0 {
        bail!("{} has no rows to shard", path.display());
    }
    let names: Vec<String> = (0..shards).map(|i| format!("shard-{i:04}")).collect();
    let mut assignment: Vec<u16> = (0..rows).map(|i| (i % shards as u64) as u16).collect();
    if let Some(seed) = seed {
        SplitMix64(seed).shuffle(&mut assignment);
    }
    write_parts(path, format, &names, &assignment, target)
}

fn format_of(path: &Path) -> Result<Format> {
    if path.is_dir() {
        bail!(
            "{} is a folder. This works on one .csv, .tsv, .jsonl or .ndjson file.",
            path.display()
        );
    }
    if !path.exists() {
        bail!("path not found: {}", path.display());
    }
    let format = Format::of(path).ok_or_else(|| {
        anyhow::anyhow!(
            "{} is not a kind of file this reads. It reads .csv, .tsv, .jsonl and .ndjson.",
            path.display()
        )
    })?;
    if format == Format::Parquet {
        // Parquet files are read. Writing them is another matter.
        bail!(
            "{} is a Parquet file. It can be summarised and its rows shown, but new files are made of .csv, .tsv, .jsonl and .ndjson files only.",
            path.display()
        );
    }
    Ok(format)
}

// ----------------------------------------------------------- reading rows

/// Hands every row of the file to `each`, as the bytes it has in the
/// file. The header row of a CSV or TSV file goes to `header` instead.
fn for_each_row(
    path: &Path,
    format: Format,
    no_header: bool,
    mut header: impl FnMut(&[u8]) -> Result<()>,
    mut each: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    let open = || File::open(path).with_context(|| format!("cannot open {}", path.display()));
    match format {
        Format::Jsonl => {
            let mut reader = BufReader::with_capacity(1 << 20, open()?);
            let mut line = Vec::new();
            loop {
                line.clear();
                if reader.read_until(b'\n', &mut line)? == 0 {
                    return Ok(());
                }
                if line.iter().all(u8::is_ascii_whitespace) {
                    continue;
                }
                each(&line)?;
            }
        }
        // Refused before it gets here: see `format_of`.
        Format::Parquet => bail!(
            "{} is a Parquet file, which is read and not split",
            path.display()
        ),
        Format::Csv | Format::Tsv => {
            let mut parsed = BufReader::with_capacity(1 << 20, open()?);
            let delimiter = match format {
                Format::Tsv => b'\t',
                _ => sniff_delimiter(parsed.fill_buf()?),
            };
            // The table reader says where each row ends. The bytes of the
            // row are then taken from a second reading of the same file,
            // which keeps them as they are: quotes, spaces and all.
            let mut rows = csv::ReaderBuilder::new()
                .delimiter(delimiter)
                .has_headers(false)
                .flexible(true)
                .from_reader(parsed);
            let mut raw = BufReader::with_capacity(1 << 20, open()?);
            let mut record = csv::ByteRecord::new();
            let mut chunk = Vec::new();
            let mut start = 0u64;
            let mut first = !no_header;
            while rows
                .read_byte_record(&mut record)
                .context("the file could not be read as a table")?
            {
                let end = rows.position().byte();
                chunk.clear();
                (&mut raw).take(end - start).read_to_end(&mut chunk)?;
                start = end;
                // Empty lines before the row came along with it.
                let from = chunk
                    .iter()
                    .position(|b| *b != b'\n' && *b != b'\r')
                    .unwrap_or(chunk.len());
                let row = &chunk[from..];
                if first {
                    first = false;
                    header(row)?;
                } else {
                    each(row)?;
                }
            }
            Ok(())
        }
    }
}

fn count_rows(path: &Path, format: Format, target: &Target) -> Result<u64> {
    let mut rows = 0u64;
    for_each_row(
        path,
        format,
        target.no_header,
        |_| Ok(()),
        |_| {
            rows += 1;
            Ok(())
        },
    )?;
    Ok(rows)
}

// ----------------------------------------------------------- writing parts

/// `data/reviews.csv` and "train" give `reviews.train.csv`.
fn part_file_name(path: &Path, part: &str) -> String {
    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "data".into());
    match path.extension() {
        Some(ext) => format!("{stem}.{part}.{}", ext.to_string_lossy()),
        None => format!("{stem}.{part}"),
    }
}

fn write_row(out: &mut impl Write, row: &[u8]) -> Result<()> {
    out.write_all(row)?;
    // The last row of a file may come without its line end.
    if row.last() != Some(&b'\n') {
        out.write_all(b"\n")?;
    }
    Ok(())
}

fn write_parts(
    path: &Path,
    format: Format,
    names: &[String],
    assignment: &[u16],
    target: &Target,
) -> Result<Vec<Part>> {
    // Beside the file unless told otherwise. A file named without a folder
    // has an empty one, and its parts are named without a folder too.
    let folder = match &target.out {
        Some(out) => out.clone(),
        None => path.parent().map(Path::to_path_buf).unwrap_or_default(),
    };
    let finals: Vec<PathBuf> = names
        .iter()
        .map(|name| folder.join(part_file_name(path, name)))
        .collect();
    if !target.force {
        if let Some(taken) = finals.iter().find(|p| p.exists()) {
            bail!(
                "{} is already there. Nothing was written. Use --force to replace it.",
                taken.display()
            );
        }
    }
    if !folder.as_os_str().is_empty() {
        std::fs::create_dir_all(&folder)
            .with_context(|| format!("cannot create {}", folder.display()))?;
    }

    // Each part is written under a passing name and given its own name
    // when all of them are complete, so that a failure half way leaves no
    // part that looks whole.
    let passing: Vec<PathBuf> = finals
        .iter()
        .map(|p| {
            let mut name = p.file_name().unwrap_or_default().to_os_string();
            name.push(".part");
            p.with_file_name(name)
        })
        .collect();

    let written = (|| -> Result<Vec<u64>> {
        let mut outs = Vec::with_capacity(passing.len());
        for p in &passing {
            let file = File::create(p).with_context(|| format!("cannot write {}", p.display()))?;
            outs.push(BufWriter::with_capacity(1 << 16, file));
        }
        let mut counts = vec![0u64; outs.len()];
        // Both closures write, one after the other, so the writers are
        // shared between them through a cell.
        let outs = std::cell::RefCell::new(outs);
        let mut next = 0usize;
        for_each_row(
            path,
            format,
            target.no_header,
            |header| {
                for out in outs.borrow_mut().iter_mut() {
                    write_row(out, header)?;
                }
                Ok(())
            },
            |row| {
                let Some(part) = assignment.get(next).copied() else {
                    bail!("{} changed while it was being read", path.display());
                };
                next += 1;
                write_row(&mut outs.borrow_mut()[part as usize], row)?;
                counts[part as usize] += 1;
                Ok(())
            },
        )?;
        if next != assignment.len() {
            bail!("{} changed while it was being read", path.display());
        }
        for mut out in outs.into_inner() {
            out.flush()?;
        }
        Ok(counts)
    })();

    let counts = match written {
        Ok(counts) => counts,
        Err(error) => {
            for p in &passing {
                let _ = std::fs::remove_file(p);
            }
            return Err(error);
        }
    };
    for (from, to) in passing.iter().zip(&finals) {
        std::fs::rename(from, to).with_context(|| format!("cannot write {}", to.display()))?;
    }

    Ok(names
        .iter()
        .zip(finals)
        .zip(counts)
        .map(|((name, path), rows)| Part {
            name: name.clone(),
            path,
            rows,
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn write(dir: &Path, name: &str, content: &str) -> PathBuf {
        let path = dir.join(name);
        std::fs::write(&path, content).unwrap();
        path
    }

    fn lines(path: &Path) -> Vec<String> {
        std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(str::to_string)
            .collect()
    }

    fn numbered(rows: usize) -> String {
        let mut content = String::from("id,label\n");
        for i in 0..rows {
            content.push_str(&format!("{i},{}\n", if i % 2 == 0 { "a" } else { "b" }));
        }
        content
    }

    #[test]
    fn a_table_is_split_into_three_new_files_and_left_as_it_was() {
        let dir = tempfile::tempdir().unwrap();
        let content = numbered(100);
        let path = write(dir.path(), "data.csv", &content);

        let parts = split(&path, 0.8, 0.1, 42, &Target::default()).unwrap();

        let summary: Vec<(&str, u64)> = parts.iter().map(|p| (p.name.as_str(), p.rows)).collect();
        assert_eq!(summary, [("train", 80), ("val", 10), ("test", 10)]);
        assert_eq!(parts[0].path, dir.path().join("data.train.csv"));
        assert_eq!(parts[1].path, dir.path().join("data.val.csv"));
        assert_eq!(parts[2].path, dir.path().join("data.test.csv"));
        // The file that was split is byte for byte what it was.
        assert_eq!(std::fs::read_to_string(&path).unwrap(), content);

        // Every part starts with the header, and every row is in exactly
        // one part.
        let mut seen = BTreeSet::new();
        for part in &parts {
            let rows = lines(&part.path);
            assert_eq!(rows[0], "id,label");
            assert_eq!(rows.len() as u64, part.rows + 1);
            for row in &rows[1..] {
                assert!(seen.insert(row.clone()), "{row} is in two parts");
            }
        }
        let all: BTreeSet<String> = content.lines().skip(1).map(str::to_string).collect();
        assert_eq!(seen, all);
        // No passing files are left behind.
        let left: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| n.ends_with(".part"))
            .collect();
        assert!(left.is_empty(), "{left:?}");
    }

    #[test]
    fn rows_keep_their_order_within_a_part() {
        let dir = tempfile::tempdir().unwrap();
        let path = write(dir.path(), "data.csv", &numbered(200));
        let parts = split(&path, 0.5, 0.25, 7, &Target::default()).unwrap();
        for part in &parts {
            let ids: Vec<u32> = lines(&part.path)[1..]
                .iter()
                .map(|l| l.split(',').next().unwrap().parse().unwrap())
                .collect();
            assert!(ids.windows(2).all(|w| w[0] < w[1]));
        }
    }

    #[test]
    fn the_same_seed_gives_the_same_split_and_another_seed_another() {
        let dir = tempfile::tempdir().unwrap();
        let path = write(dir.path(), "data.csv", &numbered(300));
        let run = |seed: u64, out: &str| {
            let target = Target {
                out: Some(dir.path().join(out)),
                ..Target::default()
            };
            let parts = split(&path, 0.8, 0.1, seed, &target).unwrap();
            std::fs::read_to_string(&parts[2].path).unwrap()
        };
        let first = run(42, "one");
        assert_eq!(first, run(42, "two"));
        assert_ne!(first, run(43, "three"));
    }

    #[test]
    fn the_generator_gives_the_same_numbers_everywhere() {
        // Known values of SplitMix64 from seed 0. A split that is repeated
        // on another machine, or with a later Zernel, depends on them.
        let mut g = SplitMix64(0);
        assert_eq!(g.next(), 0xE220_A839_7B1D_CDAF);
        assert_eq!(g.next(), 0x6E78_9E6A_A1B9_65F4);
        assert_eq!(g.next(), 0x06C4_5D18_8009_454F);
        let mut g = SplitMix64(1);
        assert!((0..1000).all(|_| g.below(7) < 7));
    }

    #[test]
    fn quoted_line_breaks_and_missing_line_ends_stay_whole() {
        let dir = tempfile::tempdir().unwrap();
        // A field with a line break in it, Windows line ends, an empty
        // line, and a last row without a line end.
        let content =
            "text,label\r\n\"two\r\nlines\",x\r\n\r\nplain,y\r\n\"a \"\"quoted\"\" word\",z";
        let path = write(dir.path(), "q.csv", content);
        let parts = split(&path, 1.0, 0.0, 1, &Target::default()).unwrap();
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].rows, 3);
        let written = std::fs::read_to_string(&parts[0].path).unwrap();
        assert_eq!(
            written,
            "text,label\r\n\"two\r\nlines\",x\r\nplain,y\r\n\"a \"\"quoted\"\" word\",z\n"
        );
    }

    #[test]
    fn a_file_without_a_header_is_split_from_its_first_line() {
        let dir = tempfile::tempdir().unwrap();
        let path = write(dir.path(), "n.tsv", "1\ta\n2\tb\n3\tc\n4\td\n");
        let target = Target {
            no_header: true,
            ..Target::default()
        };
        let parts = split(&path, 0.5, 0.5, 3, &target).unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0].rows + parts[1].rows, 4);
        assert_eq!(parts[1].path, dir.path().join("n.val.tsv"));
        let mut all = lines(&parts[0].path);
        all.extend(lines(&parts[1].path));
        all.sort();
        assert_eq!(all, ["1\ta", "2\tb", "3\tc", "4\td"]);
    }

    #[test]
    fn json_lines_are_split_line_by_line() {
        let dir = tempfile::tempdir().unwrap();
        let mut content = String::new();
        for i in 0..10 {
            content.push_str(&format!("{{\"id\": {i}}}\n"));
            if i == 4 {
                content.push('\n');
            }
        }
        let path = write(dir.path(), "d.jsonl", content.trim_end());
        let parts = split(&path, 0.6, 0.2, 5, &Target::default()).unwrap();
        let summary: Vec<(&str, u64)> = parts.iter().map(|p| (p.name.as_str(), p.rows)).collect();
        assert_eq!(summary, [("train", 6), ("val", 2), ("test", 2)]);
        let mut all: Vec<String> = parts.iter().flat_map(|p| lines(&p.path)).collect();
        all.sort();
        let mut expected: Vec<String> = (0..10).map(|i| format!("{{\"id\": {i}}}")).collect();
        expected.sort();
        assert_eq!(all, expected);
    }

    #[test]
    fn what_is_left_goes_to_validation_when_nothing_is_meant_for_test() {
        assert_eq!(sizes(10, 0.8, 0.2).unwrap(), (8, 2, 0));
        assert_eq!(sizes(7, 0.9, 0.1).unwrap(), (6, 1, 0));
        assert_eq!(sizes(100, 0.8, 0.1).unwrap(), (80, 10, 10));
        assert_eq!(sizes(3, 0.8, 0.1).unwrap(), (2, 0, 1));
        assert_eq!(sizes(1, 0.8, 0.1).unwrap(), (1, 0, 0));
        assert_eq!(sizes(10, 1.0, 0.0).unwrap(), (10, 0, 0));
        assert!(sizes(10, 0.8, 0.3).is_err());
        assert!(sizes(10, 0.0, 0.5).is_err());
        assert!(sizes(10, 0.5, -0.1).is_err());
        assert!(sizes(10, f64::NAN, 0.1).is_err());
    }

    #[test]
    fn a_part_that_exists_is_not_replaced_unless_asked() {
        let dir = tempfile::tempdir().unwrap();
        let path = write(dir.path(), "data.csv", &numbered(10));
        let taken = write(dir.path(), "data.val.csv", "mine\n");

        let error = split(&path, 0.8, 0.1, 42, &Target::default())
            .unwrap_err()
            .to_string();
        assert!(error.contains("data.val.csv"), "{error}");
        assert!(error.contains("--force"), "{error}");
        assert_eq!(std::fs::read_to_string(&taken).unwrap(), "mine\n");
        assert!(!dir.path().join("data.train.csv").exists());

        let target = Target {
            force: true,
            ..Target::default()
        };
        split(&path, 0.8, 0.1, 42, &target).unwrap();
        assert_eq!(lines(&taken)[0], "id,label");
    }

    #[test]
    fn parts_can_go_to_another_folder_which_is_made() {
        let dir = tempfile::tempdir().unwrap();
        let path = write(dir.path(), "data.csv", &numbered(10));
        let out = dir.path().join("parts").join("v1");
        let target = Target {
            out: Some(out.clone()),
            ..Target::default()
        };
        let parts = split(&path, 0.8, 0.1, 42, &target).unwrap();
        assert!(parts.iter().all(|p| p.path.starts_with(&out)));
        assert!(out.join("data.train.csv").is_file());
    }

    #[test]
    fn what_cannot_be_split_is_refused_in_words() {
        let dir = tempfile::tempdir().unwrap();
        let target = Target::default();
        let folder = split(dir.path(), 0.8, 0.1, 1, &target)
            .unwrap_err()
            .to_string();
        assert!(folder.contains("is a folder"), "{folder}");
        let missing = split(&dir.path().join("no.csv"), 0.8, 0.1, 1, &target)
            .unwrap_err()
            .to_string();
        assert!(missing.contains("path not found"), "{missing}");
        let parquet = write(dir.path(), "d.parquet", "PAR1");
        let kind = split(&parquet, 0.8, 0.1, 1, &target)
            .unwrap_err()
            .to_string();
        assert!(kind.contains(".csv, .tsv, .jsonl"), "{kind}");
        let empty = write(dir.path(), "e.csv", "a,b\n");
        let none = split(&empty, 0.8, 0.1, 1, &target).unwrap_err().to_string();
        assert!(none.contains("no rows"), "{none}");
        assert!(!dir.path().join("e.train.csv").exists());
    }

    #[test]
    fn shards_take_the_rows_in_turn() {
        let dir = tempfile::tempdir().unwrap();
        let path = write(dir.path(), "data.csv", &numbered(10));
        let parts = shard(&path, 3, None, &Target::default()).unwrap();
        let rows: Vec<u64> = parts.iter().map(|p| p.rows).collect();
        assert_eq!(rows, [4, 3, 3]);
        assert_eq!(parts[0].path, dir.path().join("data.shard-0000.csv"));
        assert_eq!(parts[2].name, "shard-0002");
        assert_eq!(lines(&parts[1].path), ["id,label", "1,b", "4,a", "7,b"]);
    }

    #[test]
    fn shards_with_a_seed_are_even_and_repeatable() {
        let dir = tempfile::tempdir().unwrap();
        let path = write(dir.path(), "data.jsonl", &{
            let mut c = String::new();
            for i in 0..50 {
                c.push_str(&format!("{{\"id\": {i}}}\n"));
            }
            c
        });
        let run = |out: &str| {
            let target = Target {
                out: Some(dir.path().join(out)),
                ..Target::default()
            };
            shard(&path, 4, Some(9), &target).unwrap()
        };
        let first = run("a");
        let second = run("b");
        let rows: Vec<u64> = first.iter().map(|p| p.rows).collect();
        assert_eq!(rows, [13, 13, 12, 12]);
        for (a, b) in first.iter().zip(&second) {
            assert_eq!(lines(&a.path), lines(&b.path));
        }
        // Not simply in turn.
        assert_ne!(
            lines(&first[0].path)[..3],
            ["{\"id\": 0}", "{\"id\": 4}", "{\"id\": 8}"]
        );
    }

    #[test]
    fn the_number_of_shards_has_limits() {
        let dir = tempfile::tempdir().unwrap();
        let path = write(dir.path(), "data.csv", &numbered(4));
        let target = Target::default();
        assert!(shard(&path, 0, None, &target).is_err());
        let error = shard(&path, MAX_SHARDS + 1, None, &target)
            .unwrap_err()
            .to_string();
        assert!(error.contains("at most 512"), "{error}");
        // More shards than rows: the later ones hold the header only.
        let parts = shard(&path, 6, None, &target).unwrap();
        assert_eq!(parts.iter().map(|p| p.rows).sum::<u64>(), 4);
        assert_eq!(lines(&parts[5].path), ["id,label"]);
    }
}
