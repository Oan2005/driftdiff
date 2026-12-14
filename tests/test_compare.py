import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from driftdiff import compare
from driftdiff.cli import app
from driftdiff.drift import psi_categorical, psi_numeric, severity

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from make_samples import make_samples  # noqa: E402


@pytest.fixture
def rng():
    return np.random.default_rng(0)


# ---- PSI ---------------------------------------------------------------


def test_psi_same_distribution_is_small(rng):
    a, b = rng.normal(0, 1, 5000), rng.normal(0, 1, 5000)
    assert psi_numeric(a, b) < 0.05


def test_psi_shifted_distribution_is_major(rng):
    a, b = rng.normal(0, 1, 5000), rng.normal(1, 1, 5000)
    assert severity(psi_numeric(a, b)) == "major"


def test_psi_low_cardinality_numeric_detects_shift():
    a = np.array([5.0] * 1000)
    b = np.array([7.0] * 1000)
    assert psi_numeric(a, b) > 0.25


def test_psi_categorical_new_category():
    a = pd.Series(["x"] * 500 + ["y"] * 500)
    b = pd.Series(["x"] * 500 + ["z"] * 500)
    assert psi_categorical(a, b) > 0.25


def test_psi_empty_side_is_nan():
    assert math.isnan(psi_numeric(np.array([]), np.array([1.0, 2.0])))


# ---- compare() on small frames ------------------------------------------


def test_identical_frames_have_no_changes(rng):
    df = pd.DataFrame({"a": rng.normal(size=500), "b": rng.choice(["x", "y"], 500)})
    result = compare(df, df.copy())
    assert not result.has_drift
    assert not result.has_changes
    assert result.summary_text() == "No meaningful changes found."


def test_schema_changes():
    old = pd.DataFrame({"keep": [1, 2], "gone": [1, 2], "customer_name": ["a", "b"], "n": [1, 2]})
    new = pd.DataFrame({"keep": [1, 2], "fresh": ["a", "b"], "customer_nme": ["a", "b"], "n": [1.5, 2.5]})
    s = compare(old, new).schema
    assert s.removed == ["gone"]
    assert s.added == ["fresh"]
    assert [(r.old, r.new) for r in s.renamed] == [("customer_name", "customer_nme")]
    assert [(d.column, d.old, d.new) for d in s.dtype_changes] == [("n", "int64", "float64")]


def test_missingness_change_is_reported():
    old = pd.DataFrame({"v": [1.0] * 100})
    new = pd.DataFrame({"v": [1.0] * 80 + [None] * 20})
    result = compare(old, new)
    assert result.missing[0].new_pct == pytest.approx(0.2)
    assert "Null rate in v rose from 0.0% to 20.0%" in result.summary_text()


def test_ignore_skips_columns(rng):
    old = pd.DataFrame({"a": rng.normal(0, 1, 500), "b": rng.normal(0, 1, 500)})
    new = pd.DataFrame({"a": rng.normal(5, 1, 500), "b": rng.normal(0, 1, 500)})
    result = compare(old, new, ignore=["a"])
    assert [c.column for c in result.columns] == ["b"]
    assert not result.has_drift


def test_bad_key_raises():
    df = pd.DataFrame({"a": [1]})
    with pytest.raises(ValueError, match="Key column"):
        compare(df, df, key="missing")


def test_sampling_keeps_true_row_counts(rng):
    old = pd.DataFrame({"a": rng.normal(size=2000)})
    new = pd.DataFrame({"a": rng.normal(size=3000)})
    result = compare(old, new, sample=500)
    assert result.sampled
    assert (result.rows_old, result.rows_new) == (2000, 3000)


# ---- the planted sample data --------------------------------------------


@pytest.fixture(scope="module")
def sample_result():
    old, new = make_samples()
    return compare(old, new, key="id")


def test_samples_catch_every_planted_change(sample_result):
    s = sample_result.summary()
    assert set(s["major_drift"]) == {"price", "region", "signup_date"}
    assert s["moderate_drift"] == ["age"]
    assert set(s["stable"]) == {"plan", "tenure_mos"}
    assert s["added_columns"] == ["referral_source"]
    assert s["removed_columns"] == ["legacy_score"]
    assert s["renamed_columns"] == {"tenure_months": "tenure_mos"}
    assert s["new_categories"] == {"region": ["MEA"]}
    assert s["missing_categories"] == {"region": ["LATAM"]}
    assert "email" in s["null_changes"]


def test_samples_row_diff(sample_result):
    r = sample_result.rows
    assert (r.only_in_old, r.only_in_new, r.duplicate_keys_new) == (800, 990, 10)


def test_samples_email_treated_as_identifier(sample_result):
    email = next(c for c in sample_result.columns if c.column == "email")
    assert email.kind == "identifier"


def test_columns_sorted_worst_first(sample_result):
    psis = [c.psi for c in sample_result.columns if not math.isnan(c.psi)]
    assert psis == sorted(psis, reverse=True)


def test_json_is_valid(sample_result, tmp_path):
    out = tmp_path / "r.json"
    sample_result.to_json(out)
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["has_drift"] is True
    assert data["rows"]["only_in_new"] == 990


# ---- CLI -----------------------------------------------------------------


@pytest.fixture
def sample_csvs(tmp_path):
    old, new = make_samples()
    old.to_csv(tmp_path / "old.csv", index=False)
    new.to_csv(tmp_path / "new.csv", index=False)
    return tmp_path / "old.csv", tmp_path / "new.csv"


def test_cli_exits_1_on_drift(sample_csvs):
    old, new = sample_csvs
    res = CliRunner().invoke(app, ["compare", str(old), str(new), "--key", "id"])
    assert res.exit_code == 1, res.output
    assert "major drift" in res.output


def test_cli_no_fail_flag(sample_csvs):
    old, new = sample_csvs
    res = CliRunner().invoke(app, ["compare", str(old), str(new), "--no-fail-on-drift"])
    assert res.exit_code == 0, res.output


def test_cli_json_file(sample_csvs, tmp_path):
    old, new = sample_csvs
    out = tmp_path / "report.json"
    res = CliRunner().invoke(app, ["compare", str(old), str(new), "-f", "json", "-o", str(out)])
    assert res.exit_code == 1
    data = json.loads(out.read_text(encoding="utf-8"))
    signup = next(c for c in data["columns"] if c["column"] == "signup_date")
    assert signup["kind"] == "datetime"  # ISO dates in the CSV were parsed


def test_cli_bad_key_exits_2(sample_csvs):
    old, new = sample_csvs
    res = CliRunner().invoke(app, ["compare", str(old), str(new), "--key", "nope"])
    assert res.exit_code == 2


# ---- HTML report -----------------------------------------------------------


def test_html_report_is_self_contained(sample_result, tmp_path):
    out = tmp_path / "report.html"
    text = sample_result.to_html(out)
    assert out.read_text(encoding="utf-8") == text
    assert text.startswith("<!DOCTYPE html>")
    assert "http://" not in text and "https://" not in text  # works offline
    assert text.count('<svg class="chart"') == 6  # every tested column has a chart
    assert "MEA" in text and "LATAM" in text


def test_html_escapes_untrusted_names():
    old = pd.DataFrame({"<b>x</b>": ["<script>alert(1)</script>"] * 10})
    new = pd.DataFrame({"<b>x</b>": ["safe"] * 10})
    text = compare(old, new).to_html()
    assert "<script>alert(1)</script>" not in text
    assert "<b>x</b>" not in text


def test_notebook_display_uses_isolated_iframe(sample_result):
    shown = sample_result._repr_html_()
    assert shown.startswith("<iframe srcdoc=")
    assert "<script>" not in shown  # report is escaped inside srcdoc


def test_cli_html_from_out_suffix(sample_csvs, tmp_path):
    old, new = sample_csvs
    out = tmp_path / "r.html"
    res = CliRunner().invoke(app, ["compare", str(old), str(new), "-o", str(out), "--no-fail-on-drift"])
    assert res.exit_code == 0, res.output
    assert out.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
