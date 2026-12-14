# driftdiff

**What changed between this dataset and the last one?** Point driftdiff at two versions of a dataset and get one readable report: schema changes, null-rate changes, new and vanished categories, and distribution drift ranked worst-first. Runs locally, no config, no sign-up.

[![PyPI](https://img.shields.io/pypi/v/driftdiff.svg)](https://pypi.org/project/driftdiff/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/Oan2005/driftdiff/blob/main/LICENSE)
![Status: alpha](https://img.shields.io/badge/status-alpha-orange.svg)

```bash
driftdiff compare old.csv new.csv --key id -o report.html --open
```

![driftdiff report overview](https://raw.githubusercontent.com/Oan2005/driftdiff/main/docs/report-overview.png)

## Why driftdiff

> **driftdiff tells you what changed between your old data and your new data, before it silently breaks your model.**

**What it is.** driftdiff compares two versions of a dataset and tells you what changed: columns added, removed or renamed, type changes, missing values, new or vanished categories, and which columns' distributions shifted, ranked worst-first.

**Who it's for.** Data scientists and data engineers who work with data that keeps arriving in new batches, and analysts who receive recurring data deliveries from a vendor or client.

**When to use it.** Before you retrain a model on fresh data, when a new data delivery lands, after an upstream system changes, or as an automatic check in a pipeline. Anywhere you'd ask *"is this new data still like the old data?"*

**Why it matters.** If the data changes silently (a category disappears, a column fills up with nulls, prices shift), the model gets worse and nobody notices until much later. Today people catch this with throwaway notebook code (`df1.describe()` next to `df2.describe()`, a few null counts, a histogram or two) that they rewrite every project. With driftdiff it's one command: give it the old file and the new file, and you get a report you can read in a minute and share.

**For example:** last month's data had a `LATAM` region; this month it's gone and a new `MEA` region appeared, and 14% of emails are suddenly empty. driftdiff flags all of that in one report. That's exactly what the [sample data](https://github.com/Oan2005/driftdiff#try-it-on-the-sample-data) shows.

## What it checks

| Check | How |
|---|---|
| **Schema** | Added / removed columns, best-effort rename detection, dtype changes |
| **Missingness** | Null % per column, old vs new |
| **Numeric drift** | PSI on quantile bins + Kolmogorov–Smirnov test |
| **Categorical drift** | PSI + chi-square, plus categories that appeared or disappeared |
| **Dates** | ISO date columns are detected and compared like numbers |
| **Rows** (with `--key`) | Rows only in old / only in new, duplicate keys |

Each column gets a severity from its PSI (Population Stability Index), the standard drift score:

| PSI | Severity |
|---|---|
| < 0.1 | ✓ stable |
| 0.1 – 0.25 | ◆ moderate |
| ≥ 0.25 | ▲ major |

ID-like columns (mostly unique values, like emails or primary keys) are skipped for drift; their null rates are still tracked.

![Per-column charts in the report](https://raw.githubusercontent.com/Oan2005/driftdiff/main/docs/report-columns.png)

## Install

```bash
pip install driftdiff

# with Parquet support
pip install "driftdiff[parquet]"
```

## Three ways to see the results

**1. HTML report.** A single self-contained file: charts are inline SVG, so it works offline and you can email it or attach it to a ticket. Hover any bar for exact values; every chart also has a table view.

```bash
driftdiff compare old.csv new.csv -o report.html --open
```

**2. In a notebook.** Put the result on the last line of a Jupyter or VS Code notebook cell and the full report renders inline.

```python
from driftdiff import compare

result = compare("old.csv", "new.csv", key="id")   # file paths or DataFrames
result
```

**3. In the terminal or CI.** A plain-English summary and a per-column table, with an exit code you can gate a pipeline on.

```text
$ driftdiff compare old.csv new.csv --key id

3 columns show major drift (signup_date, region, price). 1 column shows moderate
drift (age). 1 column added (referral_source). 1 column removed (legacy_score).
'tenure_months' looks renamed to 'tenure_mos'. 'age' changed type from int64 to
float64. 1 new category in region (MEA). 1 category disappeared from region
(LATAM). Null rate in email rose from 1.0% to 14.0%. By 'id': 800 rows only in
old, 990 only in new, 10 duplicate keys in new.
```

## CLI reference

```text
driftdiff compare OLD NEW [options]

  -o, --out PATH                 write the report (.html / .json picks the format)
  -f, --format text|html|json    output format (default: from --out, else text)
      --open                     open the HTML report in your browser
  -k, --key COLUMN               join key for row-level diffs
  -t, --threshold FLOAT          PSI at which a column counts as drifted (default 0.1)
      --ignore a,b               columns to skip
      --sample N                 max rows per side for drift tests (large files)
      --no-fail-on-drift         always exit 0
```

Supported inputs: `.csv`, `.tsv`, `.parquet`.

**Exit codes:** `0` no drift · `1` drift at or above the threshold · `2` bad input. Use it as a CI gate:

```yaml
- run: driftdiff compare data/reference.parquet data/latest.parquet -o drift.json
```

## Python API

```python
from driftdiff import compare

result = compare(old_df, new_df, key="id", ignore=["updated_at"], threshold=0.1)

result.has_drift          # bool, for pipeline assertions
result.drifted            # columns at or above the threshold, worst first
result.summary()          # dict of what changed
result.summary_text()     # the plain-English paragraph
result.to_html("report.html")
result.to_json("report.json")
```

## Try it on the sample data

The repo ships two sample datasets with known, planted changes (see [`examples/make_samples.py`](https://github.com/Oan2005/driftdiff/blob/main/examples/make_samples.py)):

```bash
git clone https://github.com/Oan2005/driftdiff.git
cd driftdiff
pip install -e ".[dev]"
driftdiff compare examples/old.csv examples/new.csv --key id -o report.html --open
pytest
```

## Roadmap

- [x] Schema, missingness, category and distribution drift
- [x] Self-contained HTML report, inline notebook view, JSON for CI
- [x] Publish to PyPI
- [ ] Warn when values like `"NA"` are silently read as missing
- [ ] LLM-written explanation of what probably caused the changes
- [ ] Scheduled checks with history and alerts

Ideas and bug reports are welcome. Open an issue.

## License

MIT © Osama Alshaikh
