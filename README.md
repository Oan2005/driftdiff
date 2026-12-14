# driftdiff

**Point it at two versions of a dataset and see what changed.** Schema, nulls, categories and distribution drift — in one command, on your own machine, no sign-up.

```bash
driftdiff compare old.csv new.csv --key id -o report.html --open
```

You get **one self-contained HTML file** (charts are inline SVG, no internet or JS libraries needed: email it, attach it to a ticket, open it offline), a plain-English summary in the terminal, and in a notebook the same report renders inline.

```
3 columns show major drift (signup_date, region, price). 1 column shows moderate
drift (age). 1 column added (referral_source). 1 column removed (legacy_score).
'tenure_months' looks renamed to 'tenure_mos'. 1 new category in region (MEA).
Null rate in email rose from 1.0% to 14.0%. By 'id': 800 rows only in old,
990 only in new, 10 duplicate keys in new.
```

## What it checks

| Check | How |
|---|---|
| Schema | added / removed / renamed columns (best-effort), dtype changes |
| Missingness | null % per column, old vs new |
| Numeric drift | PSI (quantile bins) + Kolmogorov–Smirnov test |
| Categorical drift | PSI + chi-square, new and disappeared categories |
| Dates | ISO date columns are parsed and compared like numbers |
| Rows (with `--key`) | rows only in old / only in new, duplicate keys |

Each column gets a severity from its PSI: **stable** < 0.1 ≤ **moderate** < 0.25 ≤ **major**. ID-like columns (mostly unique values) are skipped for drift.

## Install (development)

```bash
pip install -e ".[dev]"
python examples/make_samples.py      # writes examples/old.csv and new.csv
driftdiff compare examples/old.csv examples/new.csv --key id
pytest
```

## CLI

```bash
driftdiff compare OLD NEW [options]

  -o, --out PATH            write the report (.html / .json picks the format)
  -f, --format text|html|json
      --open                open the HTML report in your browser
  -k, --key COLUMN          join key for row-level diffs
  -t, --threshold FLOAT     PSI that counts as drift (default 0.1)
      --ignore a,b          columns to skip
      --sample N            max rows per side for drift tests
      --no-fail-on-drift    always exit 0
```

Exit codes: `0` no drift, `1` drift at or above the threshold (handy as a CI gate), `2` bad input.

## Python

```python
from driftdiff import compare

result = compare(old_df, new_df, key="id")   # DataFrames or file paths
result.has_drift        # bool, for pipeline assertions
result.summary()        # dict of what changed
result.summary_text()   # plain-English paragraph
result.to_json("report.json")
result.to_html("report.html")

result                  # last line of a Jupyter / VS Code notebook cell: full report inline
```

## Roadmap

- [x] HTML report (single portable file, charts per column, inline in notebooks)
- [ ] Publish to PyPI
- [ ] LLM-written explanation of the changes
- [ ] Scheduled checks and alerts (hosted)

MIT licensed.
