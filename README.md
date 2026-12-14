# driftdiff

**What changed between this dataset and the last one?** Point driftdiff at two versions of a dataset and get one readable report: schema changes, null-rate changes, new and vanished categories, and distribution drift ranked worst-first. Runs locally, no config, no sign-up.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
![Status: alpha](https://img.shields.io/badge/status-alpha-orange.svg)

```bash
driftdiff compare old.csv new.csv --key id -o report.html --open
```

![driftdiff report overview](docs/report-overview.png)

## Why

Before every retrain or every new data drop, someone writes the same throwaway notebook cells: `df1.describe()` next to `df2.describe()`, a few null counts, a histogram or two. It's slow, easy to get wrong and never saved. driftdiff runs that whole check in one command and gives you something you can read, share and gate CI on.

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

![Per-column charts in the report](docs/report-columns.png)

## Install

```bash
pip install "git+https://github.com/Oan2005/driftdiff.git"

# Parquet support
pip install "driftdiff[parquet] @ git+https://github.com/Oan2005/driftdiff.git"
```

PyPI release coming soon.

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

The repo ships two sample datasets with known, planted changes (see [`examples/make_samples.py`](examples/make_samples.py)):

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
- [ ] Publish to PyPI
- [ ] Warn when values like `"NA"` are silently read as missing
- [ ] LLM-written explanation of what probably caused the changes
- [ ] Scheduled checks with history and alerts

Ideas and bug reports are welcome. Open an issue.

## License

MIT © Osama Alshaikh
