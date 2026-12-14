"""The main entry point: compare(old, new)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import pandas as pd

from driftdiff.drift import column_drift
from driftdiff.loaders import Source, load
from driftdiff.result import CompareResult, MissingChange, RowDiff
from driftdiff.schema import diff_schema


def compare(
    old: Source,
    new: Source,
    *,
    key: str | None = None,
    ignore: Iterable[str] | None = None,
    threshold: float = 0.1,
    sample: int | None = None,
    bins: int = 10,
) -> CompareResult:
    """Compare two versions of a dataset.

    Args:
        old, new: DataFrames or paths to CSV / TSV / Parquet files.
        key: Optional join key for row-level diffs (rows only in old/new, duplicates).
        ignore: Columns to leave out entirely.
        threshold: PSI at or above which a column counts as drifted (0.1 moderate, 0.25 major).
        sample: If set, drift is computed on at most this many rows per side.
        bins: Number of quantile bins for numeric PSI.
    """
    old_df, new_df = load(old), load(new)
    ignore_set = set(ignore or [])
    warnings: list[str] = []

    if key is not None:
        for name, df in (("old", old_df), ("new", new_df)):
            if key not in df.columns:
                raise ValueError(f"Key column '{key}' is not in the {name} dataset.")

    schema = diff_schema(old_df, new_df, ignore_set)
    pairs = [(c, c) for c in old_df.columns if c in new_df.columns and c not in ignore_set]
    pairs += [(r.old, r.new) for r in schema.renamed]

    missing = [
        MissingChange(column=b, old_pct=_null_pct(old_df[a]), new_pct=_null_pct(new_df[b]))
        for a, b in pairs
    ]
    rows = _row_diff(old_df, new_df, key) if key else None

    rows_old, rows_new = len(old_df), len(new_df)
    sampled = False
    if sample is not None and sample > 0:
        if len(old_df) > sample:
            old_df, sampled = old_df.sample(sample, random_state=0), True
        if len(new_df) > sample:
            new_df, sampled = new_df.sample(sample, random_state=0), True

    columns = [
        column_drift(old_df[a], new_df[b], name=b, bins=bins)
        for a, b in pairs
        if b != key
    ]
    columns.sort(key=lambda c: (math.isnan(c.psi), -c.psi if not math.isnan(c.psi) else 0))

    return CompareResult(
        rows_old=rows_old,
        rows_new=rows_new,
        schema=schema,
        missing=missing,
        columns=columns,
        rows=rows,
        threshold=threshold,
        sampled=sampled,
        warnings=warnings,
        old_label=_label(old, "old"),
        new_label=_label(new, "new"),
    )


def _label(src: Source, fallback: str) -> str:
    return fallback if isinstance(src, pd.DataFrame) else Path(src).name


def _null_pct(s: pd.Series) -> float:
    return float(s.isna().mean()) if len(s) else 0.0


def _row_diff(old: pd.DataFrame, new: pd.DataFrame, key: str) -> RowDiff:
    old_keys = set(old[key].dropna())
    new_keys = set(new[key].dropna())
    return RowDiff(
        key=key,
        duplicate_keys_old=int(old[key].duplicated().sum()),
        duplicate_keys_new=int(new[key].duplicated().sum()),
        only_in_old=len(old_keys - new_keys),
        only_in_new=len(new_keys - old_keys),
        in_both=len(old_keys & new_keys),
    )
