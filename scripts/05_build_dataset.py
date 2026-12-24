"""Chunk 5: build data/processed/meetings.csv (one row per decision).

Usage (from the project root):
    python scripts/05_build_dataset.py

Needs the outputs of scripts 01-04. Runs without the projections file, but
then rules 4-5 and the ML models cannot be estimated (a warning is printed).

Written with Claude (Anthropic); see docs/ai_use.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402
from src import dataset, licensed, meetings  # noqa: E402

INTERIM = ROOT / "data" / "interim"
OUT = ROOT / "data" / "processed"
PRIVATE = ROOT / "data" / "private" / "G8_Macros.xlsx"
SPLITS = [("2001-06", 2001, 2006), ("2007-09", 2007, 2009), ("2010-13", 2010, 2013), ("2014-21", 2014, 2021),
          ("2022-23", 2022, 2023), ("2024-25", 2024, 2025), ("2026", 2026, 2026)]


def daily(name: str) -> pd.DataFrame:
    return pd.read_csv(INTERIM / name, parse_dates=["date"]).set_index("date").sort_index()


def main() -> int:
    cal = meetings.load_calendar(ROOT / "data" / "manual" / "ecb_decision_dates.csv")
    rtd = pd.read_csv(INTERIM / "rtd_features_by_vintage.csv", parse_dates=["vintage"])
    esi = pd.read_csv(INTERIM / "esi_monthly.csv", parse_dates=["available_from"])
    mpd_path = INTERIM / "mpd_annual.csv"
    mpd = pd.read_csv(mpd_path) if mpd_path.exists() else None
    e = licensed.load_euribor(PRIVATE)
    market = daily("market_daily.csv")
    signals = None
    if e is not None:
        signals = licensed.euribor_signals(e).join(licensed.euribor_level_signals(e, dataset.overnight(market)))
    df = dataset.build(cal, daily("key_rates_daily.csv"), rtd, esi, daily("fred_daily.csv"),
                       market, mpd, signals)
    OUT.mkdir(parents=True, exist_ok=True)
    lic = [c for c in df if c.startswith(("eur_", "eurl_"))]   # from licensed data: stays in data/private
    if lic:
        df[lic].to_csv(PRIVATE.parent / "euribor_signals.csv", float_format="%.6g")
    df.drop(columns=lic).to_csv(OUT / "meetings.csv", float_format="%.6g")
    print(f"{len(df)} decisions, {df.index[0].date()} to {df.index[-1].date()}; "
          f"{int(df['d_dfr'].isna().sum())} with unknown outcome")
    if mpd is None:
        print("WARNING: no staff projections (run scripts/04_fetch_calendar_projections.py)")

    print("\nDecisions per period (the effective sample)")
    for r in dataset.RATES:
        y = dataset.to_class(df[f"delta_next__{r}"], 3)
        t = pd.DataFrame({n: [int(((df.index.year >= a) & (df.index.year <= b) & (y == k)).sum()) for k in range(3)]
                          for n, a, b in SPLITS}, index=C.CLASS_NAMES[3])
        print(f"\ntarget rate = {r}\n{t.to_string()}")

    print("\nMissing values in the features")
    have = [c for c in C.FEATURES if c in dataset.select_rate(df, C.TARGET_RATE)]
    miss = dataset.select_rate(df, C.TARGET_RATE)[have].isna()
    for c in have:
        if miss[c].any():
            print(f"  {c:18s} {int(miss[c].sum()):3d}  first {miss.index[miss[c]][0].date()}  last {miss.index[miss[c]][-1].date()}")
    old = df[df["rtd_age_days"] > 30]
    print("\nMeetings whose real-time macro vintage is more than 30 days old")
    print("  " + ", ".join(f"{d.date()} ({a}d)" for d, a in old["rtd_age_days"].items()))
    # the information set must never reach into the meeting day
    assert (df["rtd_vintage"] < df.index).all()
    return 0


if __name__ == "__main__":
    sys.exit(main())
