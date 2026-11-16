// Copyright (C) 2026 Dyber, Inc. Proprietary.

//! Reading Parquet files, for the summary of a dataset and for its rows.
//!
//! A Parquet file keeps a table column by column, in groups of rows, and
//! says at its end what the columns are and how many rows there are. So
//! unlike a CSV file it does not have to be read from its first line to
//! reach its millionth row: the groups before it are passed over.
//!
//! Only reading is done here, with the `parquet` crate of the Apache
//! Arrow project, without Arrow itself. The usual compressions are read:
//! Snappy, Zstandard, gzip, LZ4 and Brotli. Encrypted files are not.
//!
//! What a value is called follows the summary of the other formats: whole
//! numbers, numbers, booleans, text and nested values. A date or a time
//! is shown as text. A timestamp the file marks as UTC is shown with
//! "+00:00", and one it does not (the usual "naive" timestamp of pandas
//! and pyarrow) without a zone: it is not known to be UTC. A floating-point column that holds only whole
//! numbers is still a column of numbers: the file says so. A NaN counts
//! as missing, which is how the usual writers mark a missing number.

use anyhow::{Context, Result};
use parquet::basic::LogicalType;
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::Field;
use std::path::Path;

/// One value of a row, as far as its kind goes, with the text to show.
#[derive(Debug, Clone, PartialEq)]
pub enum Held {
    Missing,
    Integer(f64, String),
    Fraction(f64, String),
    Boolean(String),
    Text(String),
    Nested(String),
}

impl Held {
    /// The value as text, or nothing for a missing one.
    pub fn shown(&self) -> Option<&str> {
        match self {
            Held::Missing => None,
            Held::Integer(_, text)
            | Held::Fraction(_, text)
            | Held::Boolean(text)
            | Held::Text(text)
            | Held::Nested(text) => Some(text),
        }
    }
}

fn whole(value: impl Into<i128> + std::fmt::Display + Copy) -> Held {
    Held::Integer(value.into() as f64, value.to_string())
}

fn floating(value: f64) -> Held {
    if value.is_finite() {
        Held::Fraction(value, value.to_string())
    } else {
        Held::Missing
    }
}

/// Bytes that are not text, as hex. Long ones are cut, with a digest of
/// all of them, so that two values that begin alike are still told apart
/// when the different values of a column are counted.
fn bytes_shown(bytes: &[u8]) -> String {
    const SHOWN: usize = 16;
    let hex: Vec<String> = bytes
        .iter()
        .take(SHOWN)
        .map(|byte| format!("{byte:02x}"))
        .collect();
    if bytes.len() <= SHOWN {
        return format!("({} bytes: {})", bytes.len(), hex.join(" "));
    }
    // FNV-1a: the same everywhere, and enough to tell values apart.
    let digest = bytes.iter().fold(0x811c_9dc5_u32, |hash, byte| {
        (hash ^ u32::from(*byte)).wrapping_mul(0x0100_0193)
    });
    format!(
        "({} bytes: {} ..., digest {digest:08x})",
        super::profile::thousands(bytes.len() as u64),
        hex.join(" ")
    )
}

/// What a field of a row holds.
pub fn held(field: &Field) -> Held {
    match field {
        Field::Null => Held::Missing,
        Field::Bool(value) => Held::Boolean(value.to_string()),
        Field::Byte(value) => whole(*value),
        Field::Short(value) => whole(*value),
        Field::Int(value) => whole(*value),
        Field::Long(value) => whole(*value),
        Field::UByte(value) => whole(*value),
        Field::UShort(value) => whole(*value),
        Field::UInt(value) => whole(*value),
        Field::ULong(value) => whole(*value),
        Field::Float(value) => floating(f64::from(*value)),
        Field::Double(value) => floating(*value),
        Field::Str(text) if text.is_empty() => Held::Missing,
        Field::Str(text) => Held::Text(text.clone()),
        Field::Bytes(bytes) => Held::Text(bytes_shown(bytes.data())),
        Field::Group(_) | Field::ListInternal(_) | Field::MapInternal(_) => {
            Held::Nested(field.to_string())
        }
        // Decimals, dates, times and what later versions of the format
        // add: as the library writes them. A decimal is a number.
        other => {
            let text = other.to_string();
            match (matches!(other, Field::Decimal(_)), text.parse::<f64>()) {
                (true, Ok(value)) if value.is_finite() => Held::Fraction(value, text),
                _ => Held::Text(text),
            }
        }
    }
}

/// A Parquet file that is open for reading.
pub struct ParquetFile {
    reader: SerializedFileReader<std::fs::File>,
    /// The names of the columns, in the order of the file.
    pub columns: Vec<String>,
    /// For each column: a timestamp the file does not mark as UTC.
    naive: Vec<bool>,
    /// How many rows the file says it has.
    pub rows: u64,
}

impl ParquetFile {
    pub fn open(path: &Path) -> Result<Self> {
        let file =
            std::fs::File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        let reader = SerializedFileReader::new(file)
            .with_context(|| format!("{} could not be read as a Parquet file", path.display()))?;
        let meta = reader.metadata().file_metadata();
        let fields = meta.schema().get_fields();
        let columns = fields
            .iter()
            .map(|field| field.name().to_string())
            .collect();
        let naive = fields
            .iter()
            .map(|field| {
                matches!(
                    field.get_basic_info().logical_type_ref(),
                    Some(LogicalType::Timestamp(time)) if !time.is_adjusted_to_u_t_c
                )
            })
            .collect();
        let rows = u64::try_from(meta.num_rows()).unwrap_or(0);
        Ok(ParquetFile {
            reader,
            columns,
            naive,
            rows,
        })
    }

    /// Gives `each` the rows from row `from` on (the first row is 0), one
    /// value for each column, until it answers false or the rows end.
    /// Groups of rows that lie wholly before `from` are not read.
    pub fn rows_from(
        &self,
        from: u64,
        mut each: impl FnMut(Vec<Held>) -> Result<bool>,
    ) -> Result<()> {
        let meta = self.reader.metadata();
        let mut at = 0u64;
        for index in 0..self.reader.num_row_groups() {
            let in_group = u64::try_from(meta.row_group(index).num_rows()).unwrap_or(0);
            if at + in_group <= from {
                at += in_group;
                continue;
            }
            let group = self
                .reader
                .get_row_group(index)
                .context("a group of rows could not be read")?;
            let rows = group
                .get_row_iter(None)
                .context("the rows of a group could not be read")?;
            for row in rows {
                let row = row.context("a row could not be read")?;
                if at < from {
                    at += 1;
                    continue;
                }
                at += 1;
                let mut values = vec![Held::Missing; self.columns.len()];
                for (place, (_, field)) in row.get_column_iter().enumerate() {
                    if let Some(value) = values.get_mut(place) {
                        *value = held(field);
                        // The library writes every timestamp as UTC.
                        if self.naive.get(place) == Some(&true) {
                            if let Held::Text(text) = value {
                                if let Some(local) = text.strip_suffix(" +00:00") {
                                    *text = local.to_string();
                                }
                            }
                        }
                    }
                }
                if !each(values)? {
                    return Ok(());
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod testing {
    //! Parquet files for tests, written with the same crate.

    use parquet::basic::Compression;
    use parquet::data_type::{BoolType, ByteArray, ByteArrayType, DoubleType, Int64Type};
    use parquet::file::properties::WriterProperties;
    use parquet::file::writer::SerializedFileWriter;
    use parquet::schema::parser::parse_message_type;
    use std::path::Path;
    use std::sync::Arc;

    /// A row of the test table: id, score, label, checked. `None` is a
    /// missing value.
    pub type TestRow = (i64, Option<f64>, Option<&'static str>, Option<bool>);

    /// Writes rows to `path`, `per_group` to a group of rows.
    pub fn write(path: &Path, rows: &[TestRow], per_group: usize, compression: Compression) {
        let schema = Arc::new(
            parse_message_type(
                "message table {
                    REQUIRED INT64 id;
                    OPTIONAL DOUBLE score;
                    OPTIONAL BYTE_ARRAY label (UTF8);
                    OPTIONAL BOOLEAN checked;
                }",
            )
            .unwrap(),
        );
        let properties = Arc::new(
            WriterProperties::builder()
                .set_compression(compression)
                .build(),
        );
        let file = std::fs::File::create(path).unwrap();
        let mut writer = SerializedFileWriter::new(file, schema, properties).unwrap();
        for chunk in rows.chunks(per_group.max(1)) {
            let mut group = writer.next_row_group().unwrap();

            let mut column = group.next_column().unwrap().unwrap();
            let ids: Vec<i64> = chunk.iter().map(|row| row.0).collect();
            column
                .typed::<Int64Type>()
                .write_batch(&ids, None, None)
                .unwrap();
            column.close().unwrap();

            // An optional column takes its values without the gaps, and a
            // level for every row: 1 where there is a value, 0 where not.
            let mut column = group.next_column().unwrap().unwrap();
            let present: Vec<f64> = chunk.iter().filter_map(|row| row.1).collect();
            let levels: Vec<i16> = chunk.iter().map(|row| i16::from(row.1.is_some())).collect();
            column
                .typed::<DoubleType>()
                .write_batch(&present, Some(&levels), None)
                .unwrap();
            column.close().unwrap();

            let mut column = group.next_column().unwrap().unwrap();
            let present: Vec<ByteArray> = chunk
                .iter()
                .filter_map(|row| row.2)
                .map(ByteArray::from)
                .collect();
            let levels: Vec<i16> = chunk.iter().map(|row| i16::from(row.2.is_some())).collect();
            column
                .typed::<ByteArrayType>()
                .write_batch(&present, Some(&levels), None)
                .unwrap();
            column.close().unwrap();

            let mut column = group.next_column().unwrap().unwrap();
            let present: Vec<bool> = chunk.iter().filter_map(|row| row.3).collect();
            let levels: Vec<i16> = chunk.iter().map(|row| i16::from(row.3.is_some())).collect();
            column
                .typed::<BoolType>()
                .write_batch(&present, Some(&levels), None)
                .unwrap();
            column.close().unwrap();

            group.close().unwrap();
        }
        writer.close().unwrap();
    }

    /// A table of `count` rows whose values can be told from the row.
    pub fn numbered(count: usize) -> Vec<TestRow> {
        (0..count)
            .map(|i| {
                (
                    i as i64,
                    (i % 7 != 3).then(|| i as f64 / 2.0),
                    (i % 5 != 4).then_some(if i % 2 == 0 { "cat" } else { "dog" }),
                    (i % 11 != 0).then_some(i % 3 == 0),
                )
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::testing::{numbered, write};
    use super::*;
    use parquet::basic::{Compression, ZstdLevel};

    fn all_rows(file: &ParquetFile, from: u64) -> Vec<Vec<Held>> {
        let mut rows = Vec::new();
        file.rows_from(from, |row| {
            rows.push(row);
            Ok(true)
        })
        .unwrap();
        rows
    }

    #[test]
    fn a_file_says_its_columns_and_rows_without_being_read_through() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("table.parquet");
        write(&path, &numbered(25), 10, Compression::UNCOMPRESSED);
        let file = ParquetFile::open(&path).unwrap();
        assert_eq!(file.columns, ["id", "score", "label", "checked"]);
        assert_eq!(file.rows, 25);
    }

    #[test]
    fn values_come_with_their_kind_and_gaps_as_missing() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("table.parquet");
        write(&path, &numbered(12), 5, Compression::UNCOMPRESSED);
        let rows = all_rows(&ParquetFile::open(&path).unwrap(), 0);
        assert_eq!(rows.len(), 12);
        assert_eq!(
            rows[1],
            [
                Held::Integer(1.0, "1".into()),
                Held::Fraction(0.5, "0.5".into()),
                Held::Text("dog".into()),
                Held::Boolean("false".into()),
            ]
        );
        // A float column stays a column of numbers where a value is whole.
        assert_eq!(rows[2][1], Held::Fraction(1.0, "1".into()));
        assert_eq!(rows[3][1], Held::Missing);
        assert_eq!(rows[4][2], Held::Missing);
        assert_eq!(rows[0][3], Held::Missing);
        assert_eq!(rows[3][3].shown(), Some("true"));
        assert_eq!(rows[3][1].shown(), None);
    }

    #[test]
    fn rows_are_reached_across_groups_without_reading_the_ones_before() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("table.parquet");
        write(&path, &numbered(95), 10, Compression::UNCOMPRESSED);
        let file = ParquetFile::open(&path).unwrap();
        for from in [0u64, 9, 10, 11, 57, 94] {
            let rows = all_rows(&file, from);
            assert_eq!(rows.len() as u64, 95 - from, "from {from}");
            assert_eq!(rows[0][0], Held::Integer(from as f64, from.to_string()));
        }
        assert!(all_rows(&file, 95).is_empty());
        assert!(all_rows(&file, 5000).is_empty());

        // Stopping when told to.
        let mut taken = 0;
        file.rows_from(20, |_| {
            taken += 1;
            Ok(taken < 3)
        })
        .unwrap();
        assert_eq!(taken, 3);
    }

    #[test]
    fn the_usual_compressions_are_read() {
        let tmp = tempfile::tempdir().unwrap();
        for (name, compression) in [
            ("snappy", Compression::SNAPPY),
            ("zstd", Compression::ZSTD(ZstdLevel::default())),
            ("lz4", Compression::LZ4_RAW),
        ] {
            let path = tmp.path().join(format!("{name}.parquet"));
            write(&path, &numbered(40), 16, compression);
            let rows = all_rows(&ParquetFile::open(&path).unwrap(), 30);
            assert_eq!(rows.len(), 10, "{name}");
            assert_eq!(rows[9][0], Held::Integer(39.0, "39".into()), "{name}");
        }
    }

    #[test]
    fn a_timestamp_is_said_to_be_utc_only_where_the_file_says_so() {
        use parquet::basic::{LogicalType, Repetition, TimeUnit, Type as Physical};
        use parquet::data_type::Int64Type;
        use parquet::file::properties::WriterProperties;
        use parquet::file::writer::SerializedFileWriter;
        use parquet::schema::types::Type;
        use std::sync::Arc;

        let column = |name: &str, utc: bool| {
            Arc::new(
                Type::primitive_type_builder(name, Physical::INT64)
                    .with_repetition(Repetition::REQUIRED)
                    .with_logical_type(Some(LogicalType::timestamp(utc, TimeUnit::MILLIS)))
                    .build()
                    .unwrap(),
            )
        };
        let schema = Arc::new(
            Type::group_type_builder("table")
                .with_fields(vec![column("local", false), column("utc", true)])
                .build()
                .unwrap(),
        );
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("times.parquet");
        let file = std::fs::File::create(&path).unwrap();
        let mut writer =
            SerializedFileWriter::new(file, schema, Arc::new(WriterProperties::builder().build()))
                .unwrap();
        let mut group = writer.next_row_group().unwrap();
        for _ in 0..2 {
            let mut column = group.next_column().unwrap().unwrap();
            column
                .typed::<Int64Type>()
                .write_batch(&[1_767_225_600_000], None, None)
                .unwrap();
            column.close().unwrap();
        }
        group.close().unwrap();
        writer.close().unwrap();

        let rows = all_rows(&ParquetFile::open(&path).unwrap(), 0);
        assert_eq!(
            rows[0],
            [
                Held::Text("2026-01-01 00:00:00.000".into()),
                Held::Text("2026-01-01 00:00:00.000 +00:00".into()),
            ]
        );
    }

    #[test]
    fn bytes_are_shown_as_hex_and_told_apart() {
        assert_eq!(bytes_shown(&[0xc1, 0xc1, 0xc1]), "(3 bytes: c1 c1 c1)");
        assert_eq!(bytes_shown(&[]), "(0 bytes: )");
        // Two long values that begin alike, as images of one size do.
        let mut a = vec![0x89, 0x50, 0x4e, 0x47];
        a.resize(2000, 7);
        let mut b = a.clone();
        b[1500] = 8;
        let (shown_a, shown_b) = (bytes_shown(&a), bytes_shown(&b));
        assert!(
            shown_a.starts_with("(2,000 bytes: 89 50 4e 47 07"),
            "{shown_a}"
        );
        assert_ne!(shown_a, shown_b);
        assert_eq!(shown_a, bytes_shown(&a.clone()));
    }

    #[test]
    fn a_file_that_is_not_parquet_is_refused_in_words() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("fake.parquet");
        std::fs::write(&path, b"id,score\n1,2\n").unwrap();
        let error = match ParquetFile::open(&path) {
            Ok(_) => panic!("a CSV file was taken for Parquet"),
            Err(error) => error.to_string(),
        };
        assert!(
            error.contains("could not be read as a Parquet file"),
            "{error}"
        );
    }
}
