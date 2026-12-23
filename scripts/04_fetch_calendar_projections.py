"""Chunk 4: staff projections (MPD) and a check of the decision calendar.

Usage (from the project root):
    python scripts/04_fetch_calendar_projections.py

1. Downloads all MPD rounds for euro-area HICP and GDP growth -> data/raw/mpd/
   and writes data/interim/mpd_annual.csv.
2. Re-reads the ECB's yearly lists of monetary policy decisions and compares
   them with data/manual/ecb_decision_dates.csv. Any difference is an error.

Written with Claude (Anthropic); see docs/ai_use.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import ecb_api, meetings, projections, raw_store  # noqa: E402

RAW = ROOT / "data" / "raw" / "mpd"
OUT = ROOT / "data" / "interim"
CAL = ROOT / "data" / "manual" / "ecb_decision_dates.csv"


def main() -> int:
    session = requests.Session()
    long, rec = ecb_api.fetch_first_working("mpd_annual", [("MPD", projections.MPD_KEY)], RAW,
                                            start=None, session=session)
    mpd = projections.parse_mpd(long)
    OUT.mkdir(parents=True, exist_ok=True)
    mpd.to_csv(OUT / "mpd_annual.csv", index=False)
    print(f"MPD: {mpd['round'].nunique()} rounds, {len(mpd)} values, saved as {rec['file']}")

    cal = meetings.load_calendar(CAL)
    table = projections.round_table(mpd["round"].unique(), pd.DatetimeIndex(cal["decision_date"]))
    n_pub = int(table["public_from"].notna().sum())
    print(f"rounds public in real time: {n_pub} of {len(table)}")

    ours = set(cal["decision_date"].dt.strftime("%Y-%m-%d"))
    theirs = set()
    for year in range(1999, cal["decision_date"].dt.year.max() + 1):
        html = raw_store.http_get(meetings.INDEX_URL.format(year=year), session=session).text
        theirs.update(meetings.parse_index(html, year))
    missing, extra = sorted(theirs - ours), sorted(ours - theirs)
    print(f"calendar: {len(ours)} dates here, {len(theirs)} on the ECB site; missing {missing}, extra {extra}")
    return 1 if missing or extra else 0


if __name__ == "__main__":
    sys.exit(main())
