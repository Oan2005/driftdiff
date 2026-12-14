"""The object compare() returns, plus its summaries and JSON export."""

from __future__ import annotations

import html
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from driftdiff.drift import ColumnDrift
from driftdiff.schema import SchemaDiff

NULL_CHANGE_TO_MENTION = 0.02  # 2 percentage points


@dataclass
class MissingChange:
    column: str
    old_pct: float
    new_pct: float

    @property
    def delta(self) -> float:
        return self.new_pct - self.old_pct


@dataclass
class RowDiff:
    key: str
    duplicate_keys_old: int
    duplicate_keys_new: int
    only_in_old: int
    only_in_new: int
    in_both: int


@dataclass
class CompareResult:
    rows_old: int
    rows_new: int
    schema: SchemaDiff
    missing: list[MissingChange]
    columns: list[ColumnDrift]
    rows: RowDiff | None = None
    threshold: float = 0.1
    sampled: bool = False
    warnings: list[str] = field(default_factory=list)
    old_label: str = "old"
    new_label: str = "new"

    # ---- quick answers -------------------------------------------------
    @property
    def drifted(self) -> list[ColumnDrift]:
        """Columns whose PSI is at or above the threshold, worst first."""
        return [c for c in self.columns if not math.isnan(c.psi) and c.psi >= self.threshold]

    @property
    def has_drift(self) -> bool:
        return bool(self.drifted)

    @property
    def has_changes(self) -> bool:
        return (
            self.has_drift
            or self.schema.has_changes
            or any(abs(m.delta) >= NULL_CHANGE_TO_MENTION for m in self.missing)
            or any(c.n_new_categories or c.n_missing_categories for c in self.columns)
            or self.rows_old != self.rows_new
        )

    def summary(self) -> dict:
        """A small dict of what changed, for notebooks and assertions."""
        by_sev: dict[str, list[str]] = {"major": [], "moderate": [], "stable": []}
        for c in self.columns:
            if c.severity in by_sev:
                by_sev[c.severity].append(c.column)
        return {
            "rows": {"old": self.rows_old, "new": self.rows_new},
            "has_drift": self.has_drift,
            "major_drift": by_sev["major"],
            "moderate_drift": by_sev["moderate"],
            "stable": by_sev["stable"],
            "added_columns": self.schema.added,
            "removed_columns": self.schema.removed,
            "renamed_columns": {r.old: r.new for r in self.schema.renamed},
            "dtype_changes": {d.column: f"{d.old} -> {d.new}" for d in self.schema.dtype_changes},
            "null_changes": {
                m.column: {"old": round(m.old_pct, 4), "new": round(m.new_pct, 4)}
                for m in self.missing
                if abs(m.delta) >= NULL_CHANGE_TO_MENTION
            },
            "new_categories": {c.column: c.new_categories for c in self.columns if c.new_categories},
            "missing_categories": {c.column: c.missing_categories for c in self.columns if c.missing_categories},
        }

    def summary_text(self) -> str:
        """Plain-English paragraph of the most important changes."""
        parts: list[str] = []
        major = [c.column for c in self.columns if c.severity == "major"]
        moderate = [c.column for c in self.columns if c.severity == "moderate"]
        if major:
            parts.append(f"{_n(len(major), 'column')} {_verb(len(major), 'shows', 'show')} major drift ({', '.join(major)}).")
        if moderate:
            parts.append(f"{_n(len(moderate), 'column')} {_verb(len(moderate), 'shows', 'show')} moderate drift ({', '.join(moderate)}).")

        s = self.schema
        if s.added:
            parts.append(f"{_n(len(s.added), 'column')} added ({', '.join(s.added)}).")
        if s.removed:
            parts.append(f"{_n(len(s.removed), 'column')} removed ({', '.join(s.removed)}).")
        for r in s.renamed:
            parts.append(f"'{r.old}' looks renamed to '{r.new}'.")
        for d in s.dtype_changes:
            parts.append(f"'{d.column}' changed type from {d.old} to {d.new}.")

        for c in self.columns:
            if c.n_new_categories:
                listed = ", ".join(c.new_categories[:5])
                parts.append(f"{_n(c.n_new_categories, 'new category', 'new categories')} in {c.column} ({listed}).")
            if c.n_missing_categories:
                listed = ", ".join(c.missing_categories[:5])
                parts.append(f"{_n(c.n_missing_categories, 'category', 'categories')} disappeared from {c.column} ({listed}).")

        for m in sorted(self.missing, key=lambda m: -abs(m.delta)):
            if abs(m.delta) >= NULL_CHANGE_TO_MENTION:
                direction = "rose" if m.delta > 0 else "fell"
                parts.append(f"Null rate in {m.column} {direction} from {m.old_pct:.1%} to {m.new_pct:.1%}.")

        if self.rows_old != self.rows_new:
            parts.append(f"Row count went from {self.rows_old:,} to {self.rows_new:,}.")
        if self.rows:
            r = self.rows
            parts.append(
                f"By '{r.key}': {r.only_in_old:,} rows only in old, {r.only_in_new:,} only in new"
                + (f", {r.duplicate_keys_new:,} duplicate keys in new" if r.duplicate_keys_new else "")
                + "."
            )

        return " ".join(parts) if parts else "No meaningful changes found."

    # ---- export --------------------------------------------------------
    def to_dict(self) -> dict:
        data = {
            "rows_old": self.rows_old,
            "rows_new": self.rows_new,
            "threshold": self.threshold,
            "sampled": self.sampled,
            "has_drift": self.has_drift,
            "summary_text": self.summary_text(),
            "schema": asdict(self.schema),
            "missing": [asdict(m) | {"delta": m.delta} for m in self.missing],
            "columns": [asdict(c) for c in self.columns],
            "rows": asdict(self.rows) if self.rows else None,
            "warnings": self.warnings,
        }
        return _json_safe(data)

    def to_json(self, path: str | Path | None = None, indent: int = 2) -> str:
        text = json.dumps(self.to_dict(), indent=indent)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    def to_html(self, path: str | Path | None = None) -> str:
        """Self-contained HTML report (inline SVG charts, no external files)."""
        from driftdiff.report import render_html

        text = render_html(self)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    def _repr_html_(self) -> str:
        """Show the full report inline in Jupyter / VS Code notebooks.

        Wrapped in an iframe so the report's styles and script can't clash with the notebook.
        """
        srcdoc = html.escape(self.to_html(), quote=True)
        return (
            f'<iframe srcdoc="{srcdoc}" style="width:100%;height:760px;border:0;border-radius:8px" '
            'title="driftdiff report"></iframe>'
        )

    def __repr__(self) -> str:
        return (
            f"<CompareResult rows {self.rows_old}->{self.rows_new}, "
            f"{len(self.drifted)} drifted column(s), has_drift={self.has_drift}>"
        )


def _n(count: int, singular: str, plural: str | None = None) -> str:
    return f"{count} {singular if count == 1 else (plural or singular + 's')}"


def _verb(count: int, singular: str, plural: str) -> str:
    return singular if count == 1 else plural


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return None if math.isnan(f) or math.isinf(f) else f
    return obj
