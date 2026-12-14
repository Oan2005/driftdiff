"""Build two sample datasets with known, planted changes.

Run:  python examples/make_samples.py
Then: driftdiff compare examples/old.csv examples/new.csv --key id

What changed on purpose, old -> new:
  price            major drift (prices went up and spread out)
  signup_date      major drift (new customers signed up a year later)
  age              moderate drift (customers a bit older); a few blanks
                   make it int64 -> float64
  region           LATAM disappeared, MEA appeared
  email            null rate 1% -> ~14%
  plan             unchanged (should stay stable)
  tenure_months    renamed to tenure_mos, same distribution (stable)
  legacy_score     removed
  referral_source  added
  id               800 ids dropped, 990 new, 10 duplicate ids in new
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent


def make_old(rng: np.random.Generator, n: int = 5000) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "id": np.arange(1, n + 1),
            "age": np.clip(rng.normal(38, 10, n), 18, 80).round().astype(int),
            "price": rng.lognormal(3.5, 0.5, n).round(2),
            "region": rng.choice(["AMER", "EU", "APAC", "LATAM"], n, p=[0.4, 0.3, 0.2, 0.1]),
            "plan": rng.choice([1, 2, 3], n, p=[0.6, 0.3, 0.1]),
            "signup_date": pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D"),
            "tenure_months": rng.integers(1, 48, n),
            "legacy_score": rng.normal(0.5, 0.15, n).round(3),
        }
    )
    df["email"] = [f"user{i}@example.com" for i in df["id"]]
    df.loc[rng.random(n) < 0.01, "email"] = None
    return df


def make_new(rng: np.random.Generator, n: int = 5200) -> pd.DataFrame:
    ids = np.arange(801, 801 + n - 10)
    ids = np.concatenate([ids, rng.choice(ids, 10, replace=False)])  # 10 duplicate keys
    df = pd.DataFrame(
        {
            "id": ids,
            "age": np.clip(rng.normal(42, 10, n), 18, 80).round().astype(int),
            "price": rng.lognormal(3.9, 0.6, n).round(2),
            "region": rng.choice(["AMER", "EU", "APAC", "MEA"], n, p=[0.4, 0.3, 0.2, 0.1]),
            "plan": rng.choice([1, 2, 3], n, p=[0.6, 0.3, 0.1]),
            "signup_date": pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D"),
            "tenure_mos": rng.integers(1, 48, n),
            "referral_source": rng.choice(["organic", "ads", "partner"], n),
        }
    )
    df["email"] = [f"user{i}@example.com" for i in df["id"]]
    df.loc[rng.random(n) < 0.14, "email"] = None
    df["age"] = df["age"].astype(float)
    df.loc[rng.random(n) < 0.005, "age"] = np.nan  # a few blanks turn the int column into float
    return df


def make_samples() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(42)
    return make_old(rng), make_new(rng)


if __name__ == "__main__":
    old, new = make_samples()
    old.to_csv(HERE / "old.csv", index=False)
    new.to_csv(HERE / "new.csv", index=False)
    print(f"Wrote {HERE / 'old.csv'} ({len(old):,} rows) and {HERE / 'new.csv'} ({len(new):,} rows)")
