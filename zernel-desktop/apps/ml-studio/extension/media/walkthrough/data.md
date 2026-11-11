## Know the data before the run

A model learns whatever the file holds, including its mistakes. The
summary of a dataset reads the whole file once and shows:

| Part | What it tells you |
|---|---|
| Worth a look | Columns that are mostly empty or always the same, rows that are exact copies, classes far from balanced |
| Columns | The kind of each column, how many rows lack a value, how many different values there are, and their range |
| How often each value appears | The count and share of every value, for columns with few different values. This is the balance of your classes |
| Rows | The first rows as they are in the file |

It reads `.csv`, `.tsv`, `.jsonl` and `.ndjson` files of any size, one row
at a time. Parquet files are not read yet.

The same summary is available in a terminal:

```
zernel data profile reviews.csv
```

The file is only read. Nothing in it is changed.
