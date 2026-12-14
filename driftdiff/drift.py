"""Per-column distribution drift: PSI, KS test, chi-square and category changes."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from driftdiff.schema import column_kind

EPS = 1e-4
MAX_CATEGORIES = 50
MAX_LISTED_CATEGORIES = 20

# Industry-standard PSI bands.
PSI_MODERATE = 0.1
PSI_MAJOR = 0.25


@dataclass
class ColumnDrift:
    column: str
    kind: str
    psi: float = math.nan
    severity: str = "n/a"
    ks_stat: float | None = None
    ks_pvalue: float | None = None
    chi2_pvalue: float | None = None
    new_categories: list[str] = field(default_factory=list)
    missing_categories: list[str] = field(default_factory=list)
    n_new_categories: int = 0
    n_missing_categories: int = 0
    stats_old: dict = field(default_factory=dict)
    stats_new: dict = field(default_factory=dict)
    dist: dict = field(default_factory=dict)  # chart data for reports
    note: str = ""


def severity(psi: float) -> str:
    if psi is None or math.isnan(psi):
        return "n/a"
    if psi >= PSI_MAJOR:
        return "major"
    if psi >= PSI_MODERATE:
        return "moderate"
    return "stable"


def _psi_from_props(old: np.ndarray, new: np.ndarray) -> float:
    old = np.clip(old, EPS, None)
    new = np.clip(new, EPS, None)
    return float(np.sum((new - old) * np.log(new / old)))


def psi_categorical(old: pd.Series, new: pd.Series) -> float:
    """PSI over the union of categories seen on either side."""
    old = old.dropna().astype(str)
    new = new.dropna().astype(str)
    if old.empty or new.empty:
        return math.nan
    cats = sorted(set(old.unique()) | set(new.unique()))
    o = old.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy(dtype=float)
    n = new.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy(dtype=float)
    return _psi_from_props(o, n)


def psi_numeric(old: np.ndarray, new: np.ndarray, bins: int = 10) -> float:
    """PSI with quantile bins taken from the old data."""
    old = np.asarray(old, dtype=float)
    new = np.asarray(new, dtype=float)
    old = old[~np.isnan(old)]
    new = new[~np.isnan(new)]
    if old.size == 0 or new.size == 0:
        return math.nan
    # Few distinct values: quantile bins collapse, so compare the values directly.
    if np.unique(old).size <= bins:
        return psi_categorical(pd.Series(old), pd.Series(new))
    interior = np.unique(np.quantile(old, np.linspace(0, 1, bins + 1)[1:-1]))
    k = interior.size + 1
    o = np.bincount(np.searchsorted(interior, old, side="right"), minlength=k) / old.size
    n = np.bincount(np.searchsorted(interior, new, side="right"), minlength=k) / new.size
    return _psi_from_props(o, n)


def chi2_pvalue(old: pd.Series, new: pd.Series) -> float | None:
    totals = old.value_counts().add(new.value_counts(), fill_value=0).sort_values(ascending=False)
    keep = list(totals.index[:MAX_CATEGORIES])
    cats = keep + (["__other__"] if len(totals) > MAX_CATEGORIES else [])

    def counts(s: pd.Series) -> np.ndarray:
        bucketed = s.where(s.isin(keep), "__other__")
        return bucketed.value_counts().reindex(cats, fill_value=0).to_numpy(dtype=float)

    table = np.vstack([counts(old), counts(new)])
    table = table[:, table.sum(axis=0) > 0]
    if table.shape[1] < 2:
        return None
    return float(stats.chi2_contingency(table)[1])


def column_drift(old: pd.Series, new: pd.Series, name: str, bins: int = 10) -> ColumnDrift:
    k_old, k_new = column_kind(old), column_kind(new)
    o, n = old.dropna(), new.dropna()
    result = ColumnDrift(column=name, kind=k_new)

    if o.empty or n.empty:
        result.note = "empty on one side; drift skipped"
        return result

    if k_old != k_new:
        result.kind = "categorical"
        result.note = f"type changed ({k_old} -> {k_new}); compared as text"
        return _categorical(o.astype(str), n.astype(str), result)

    if _looks_like_identifier(o, n, k_old):
        result.kind = "identifier"
        result.note = "ID-like (mostly unique); drift skipped"
        return result

    if k_old == "categorical":
        return _categorical(o.astype(str), n.astype(str), result)

    ov, nv = _to_float(o), _to_float(n)
    result.psi = psi_numeric(ov, nv, bins=bins)
    ks = stats.ks_2samp(ov, nv)
    result.ks_stat = float(ks.statistic)
    result.ks_pvalue = float(ks.pvalue)
    describe = _datetime_stats if k_old == "datetime" else _numeric_stats
    result.stats_old = describe(ov)
    result.stats_new = describe(nv)
    result.dist = numeric_dist(ov, nv, is_datetime=k_old == "datetime")
    result.severity = severity(result.psi)
    return result


def _categorical(o: pd.Series, n: pd.Series, result: ColumnDrift) -> ColumnDrift:
    result.psi = psi_categorical(o, n)
    result.chi2_pvalue = chi2_pvalue(o, n)
    o_counts, n_counts = o.value_counts(), n.value_counts()
    new_cats = [c for c in n_counts.index if c not in o_counts.index]
    gone_cats = [c for c in o_counts.index if c not in n_counts.index]
    result.n_new_categories = len(new_cats)
    result.n_missing_categories = len(gone_cats)
    result.new_categories = [str(c) for c in new_cats[:MAX_LISTED_CATEGORIES]]
    result.missing_categories = [str(c) for c in gone_cats[:MAX_LISTED_CATEGORIES]]
    result.stats_old = {"count": int(o.size), "unique": int(o_counts.size), "top": str(o_counts.index[0])}
    result.stats_new = {"count": int(n.size), "unique": int(n_counts.size), "top": str(n_counts.index[0])}
    result.dist = category_dist(o, n)
    result.severity = severity(result.psi)
    return result


HIST_BINS = 20
MAX_CHART_CATEGORIES = 12


def category_dist(o: pd.Series, n: pd.Series) -> dict:
    """Share of rows per category, old vs new; the long tail folds into 'Other'."""
    po, pn = o.value_counts(normalize=True), n.value_counts(normalize=True)
    combined = po.add(pn, fill_value=0).sort_values(ascending=False)
    labels = [str(c) for c in combined.index[:MAX_CHART_CATEGORIES]]
    old = [float(po.get(c, 0.0)) for c in combined.index[:MAX_CHART_CATEGORIES]]
    new = [float(pn.get(c, 0.0)) for c in combined.index[:MAX_CHART_CATEGORIES]]
    if len(combined) > MAX_CHART_CATEGORIES:
        labels.append(f"Other ({len(combined) - MAX_CHART_CATEGORIES})")
        old.append(max(0.0, 1.0 - sum(old)))
        new.append(max(0.0, 1.0 - sum(new)))
    return {"type": "bars", "labels": labels, "old": old, "new": new}


def numeric_dist(ov: np.ndarray, nv: np.ndarray, is_datetime: bool = False) -> dict:
    """Histogram on shared bins (share of rows per bin), old vs new.

    Bins span the 0.5th-99.5th percentiles of both sides; values outside are
    counted in the first or last bin so the shape stays readable.
    """
    both = np.concatenate([ov, nv])
    distinct = np.unique(both)
    if distinct.size <= MAX_CHART_CATEGORIES and not is_datetime:
        labels = [_fmt_num(v) for v in distinct]
        old = [float(np.mean(ov == v)) for v in distinct]
        new = [float(np.mean(nv == v)) for v in distinct]
        return {"type": "bars", "labels": labels, "old": old, "new": new}

    lo, hi = float(both.min()), float(both.max())
    if lo == hi:
        return {}
    # Long tails would squash the chart into one or two bins: trim them to the
    # 0.5-99.5th percentiles when the full range is far wider than that core.
    p_lo, p_hi = (float(x) for x in np.percentile(both, [0.5, 99.5]))
    if p_hi > p_lo and (hi - lo) > 3 * (p_hi - p_lo):
        lo, hi = p_lo, p_hi
    edges = np.linspace(lo, hi, HIST_BINS + 1)
    old = np.histogram(np.clip(ov, lo, hi), bins=edges)[0] / ov.size
    new = np.histogram(np.clip(nv, lo, hi), bins=edges)[0] / nv.size
    return {
        "type": "hist",
        "edges": [float(e) for e in edges],
        "old": [float(x) for x in old],
        "new": [float(x) for x in new],
        "datetime": is_datetime,
        "clipped": bool((both < lo).any() or (both > hi).any()),
    }


def _fmt_num(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:.4g}"


def _looks_like_identifier(o: pd.Series, n: pd.Series, kind: str) -> bool:
    if kind == "numeric":
        return (
            pd.api.types.is_integer_dtype(o)
            and o.size > 50
            and o.is_unique
            and n.is_unique
        )
    if kind == "categorical":
        unique = o.nunique()
        return unique > 50 and unique / o.size > 0.5
    return False


def _to_float(s: pd.Series) -> np.ndarray:
    if pd.api.types.is_datetime64_any_dtype(s):
        if getattr(s.dt, "tz", None) is not None:
            s = s.dt.tz_convert(None)
        return (s - pd.Timestamp(0)).dt.total_seconds().to_numpy(dtype=float)
    return s.to_numpy(dtype=float)


def _numeric_stats(v: np.ndarray) -> dict:
    return {
        "count": int(v.size),
        "mean": float(v.mean()),
        "std": float(v.std(ddof=1)) if v.size > 1 else math.nan,
        "min": float(v.min()),
        "p1": float(np.percentile(v, 1)),
        "median": float(np.median(v)),
        "p99": float(np.percentile(v, 99)),
        "max": float(v.max()),
    }


def _datetime_stats(v: np.ndarray) -> dict:
    def iso(x: float) -> str:
        ts = pd.Timestamp(x, unit="s")
        return ts.strftime("%Y-%m-%d") if ts == ts.normalize() else ts.strftime("%Y-%m-%d %H:%M")

    return {
        "count": int(v.size),
        "min": iso(v.min()),
        "median": iso(float(np.median(v))),
        "max": iso(v.max()),
    }
