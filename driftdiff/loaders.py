"""Read datasets from files (or pass DataFrames straight through)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Union

import pandas as pd

Source = Union[str, Path, pd.DataFrame]

_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}([ T]\d{2}:\d{2}(:\d{2}(\.\d+)?)?)?(Z|[+-]\d{2}:?\d{2})?$")


def load(src: Source) -> pd.DataFrame:
    """Return a DataFrame from a DataFrame, CSV, TSV or Parquet file."""
    if isinstance(src, pd.DataFrame):
        return src

    path = Path(src)
    if not path.exists():
        raise FileNotFoundError(f"No such file: {path}")

    suffix = path.suffix.lower()
    if suffix in {".csv", ".txt"}:
        df = pd.read_csv(path)
    elif suffix == ".tsv":
        df = pd.read_csv(path, sep="\t")
    elif suffix in {".parquet", ".pq"}:
        try:
            df = pd.read_parquet(path)
        except ImportError as exc:  # pragma: no cover - depends on env
            raise ImportError(
                "Reading Parquet needs pyarrow: pip install 'driftdiff[parquet]'"
            ) from exc
    else:
        raise ValueError(f"Unsupported file type '{suffix}'. Use .csv, .tsv or .parquet.")

    return _parse_iso_dates(df)


def _parse_iso_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Turn text columns that clearly hold ISO dates into datetimes."""
    for col in df.columns:
        s = df[col]
        if not (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)):
            continue
        head = s.dropna().astype(str).head(20)
        if head.empty or not head.map(lambda v: bool(_ISO_DATE.match(v))).all():
            continue
        parsed = pd.to_datetime(s, errors="coerce", format="ISO8601")
        # Only accept the conversion if it didn't throw away real values.
        if parsed.notna().sum() == s.notna().sum():
            df[col] = parsed
    return df
