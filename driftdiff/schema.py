"""Schema-level differences: added, removed, renamed columns and dtype changes."""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher

import pandas as pd

RENAME_SIMILARITY = 0.75


def column_kind(s: pd.Series) -> str:
    """Classify a column as numeric, datetime or categorical."""
    if pd.api.types.is_bool_dtype(s):
        return "categorical"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    if pd.api.types.is_numeric_dtype(s):
        return "numeric"
    return "categorical"


@dataclass
class DtypeChange:
    column: str
    old: str
    new: str


@dataclass
class Rename:
    old: str
    new: str
    similarity: float


@dataclass
class SchemaDiff:
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    renamed: list[Rename] = field(default_factory=list)
    dtype_changes: list[DtypeChange] = field(default_factory=list)

    @property
    def has_changes(self) -> bool:
        return bool(self.added or self.removed or self.renamed or self.dtype_changes)


def diff_schema(old: pd.DataFrame, new: pd.DataFrame, ignore: set[str] | None = None) -> SchemaDiff:
    ignore = ignore or set()
    old_cols = [c for c in old.columns if c not in ignore]
    new_cols = [c for c in new.columns if c not in ignore]

    removed = [c for c in old_cols if c not in new.columns]
    added = [c for c in new_cols if c not in old.columns]
    renamed = _detect_renames(old, new, removed, added)

    renamed_old = {r.old for r in renamed}
    renamed_new = {r.new for r in renamed}

    pairs = [(c, c) for c in old_cols if c in new.columns] + [(r.old, r.new) for r in renamed]
    dtype_changes = [
        DtypeChange(column=b, old=str(old[a].dtype), new=str(new[b].dtype))
        for a, b in pairs
        if str(old[a].dtype) != str(new[b].dtype)
    ]

    return SchemaDiff(
        added=[c for c in added if c not in renamed_new],
        removed=[c for c in removed if c not in renamed_old],
        renamed=renamed,
        dtype_changes=dtype_changes,
    )


def _detect_renames(
    old: pd.DataFrame, new: pd.DataFrame, removed: list[str], added: list[str]
) -> list[Rename]:
    """Best-effort: a removed and an added column of the same kind with similar names."""
    renames: list[Rename] = []
    available = list(added)
    for r in removed:
        best, best_score = None, RENAME_SIMILARITY
        for a in available:
            if column_kind(old[r]) != column_kind(new[a]):
                continue
            score = SequenceMatcher(None, str(r).lower(), str(a).lower()).ratio()
            if score >= best_score:
                best, best_score = a, score
        if best is not None:
            renames.append(Rename(old=r, new=best, similarity=round(best_score, 3)))
            available.remove(best)
    return renames
