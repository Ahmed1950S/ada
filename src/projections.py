"""Chunk 4: staff projections (ECB Macroeconomic Projection Database, MPD).

Round codes: W = March, G = June, S = September, A = December, then the year.

Two different information sets (never mix them)
-----------------------------------------------
Part A (forecasting)       the last round that was PUBLIC before the meeting.
Part C (reaction function) the round presented AT the meeting.

"In the database" does not mean "public at the time". The database goes back
to March 1999, but:
  * June and December rounds were first published in December 2000, in the
    Monthly Bulletin about a week AFTER the meeting;
  * March and September rounds were first published on 2 September 2004
    (first "ECB staff" entry on the ECB's list of projection releases).
Older March/September rounds are therefore usable in Part C only.

One number per meeting
----------------------
Projections are for calendar years, so "next year" is 21 months away in March
and 12 in December. We read off a constant horizon instead: the annual
averages sit at mid-year, and we interpolate linearly to 12 months after the
meeting. Beyond the last projected year the last value is held.

Written with Claude (Anthropic); see docs/ai_use.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MPD_KEY = "A.U2.HIC+YER.A..0000"   # annual, euro area, HICP and real GDP growth, all rounds
ITEMS = {"HIC": "proj_hicp", "YER": "proj_gdp"}
FIRST_PUBLIC = pd.Timestamp("2000-12-01")           # first published round: A00
FIRST_PUBLIC_MARSEP = pd.Timestamp("2004-09-01")    # first published W/S round: S04
# (first possible day, last possible day) of the meeting that presents a round.
# September starts on 31 August because S06 was presented on 31 August 2006.
WINDOWS = {"W": ((3, 1), (3, 31)), "G": ((6, 1), (6, 30)),
           "S": ((8, 31), (9, 30)), "A": ((12, 1), (12, 31))}


def round_year(code: str) -> int:
    yy = int(code[1:])
    return 1900 + yy if yy >= 90 else 2000 + yy


def parse_mpd(long: pd.DataFrame) -> pd.DataFrame:
    """ECB long frame (KEY, TIME_PERIOD, OBS_VALUE) -> item, round, year, value."""
    parts = long["KEY"].str.split(".", expand=True)      # MPD.A.U2.<ITEM>.A.<ROUND>.0000
    out = pd.DataFrame({
        "item": parts[3], "round": parts[5],
        "year": long["TIME_PERIOD"].astype(int), "value": long["OBS_VALUE"].astype(float),
    })
    return out.dropna(subset=["value"]).sort_values(["item", "round", "year"]).reset_index(drop=True)


def round_table(rounds, meetings: pd.DatetimeIndex) -> pd.DataFrame:
    """For each round: the meeting that presented it and the first day the
    public could use it (NaT = not published in real time)."""
    rows = []
    for code in sorted(set(rounds), key=lambda c: (round_year(c), "WGSA".index(c[0]))):
        (m1, d1), (m2, d2) = WINDOWS[code[0]]
        y = round_year(code)
        lo, hi = pd.Timestamp(y, m1, d1), pd.Timestamp(y, m2, d2)
        hit = meetings[(meetings >= lo) & (meetings <= hi)]
        presented = hit[0] if len(hit) else pd.NaT
        if pd.isna(presented) or presented < FIRST_PUBLIC:
            public = pd.NaT
        elif presented >= FIRST_PUBLIC_MARSEP:
            public = presented + pd.Timedelta(days=1)    # released at the press conference
        elif code[0] in "GA":
            public = (presented + pd.offsets.MonthBegin(1)).normalize()  # Monthly Bulletin, conservative
        else:
            public = pd.NaT
        rows.append({"round": code, "presented": presented, "public_from": public})
    return pd.DataFrame(rows)


def at_horizon(years, values, day: pd.Timestamp, months: int = 12) -> float:
    """Annual averages placed at 1 July, interpolated to `day` + `months`."""
    order = np.argsort(years)
    x = np.array([pd.Timestamp(int(y), 7, 1).toordinal() for y in np.asarray(years)[order]], float)
    t = (pd.Timestamp(day) + pd.DateOffset(months=months)).toordinal()
    return float(np.interp(t, x, np.asarray(values, float)[order]))


def projections_at(mpd: pd.DataFrame, table: pd.DataFrame, day: pd.Timestamp, use: str) -> dict:
    """Projected inflation and growth 12 months after `day`.
    use="public"     Part A: last round the public had before the meeting
    use="presented"  the round presented at this meeting (NaN if none)
    use="council"    Part C: last round the Governing Council had seen,
                     including the one on the table at this meeting"""
    day = pd.Timestamp(day)
    if use == "public":
        ok = table[table["public_from"] <= day]
        code = ok.sort_values("presented")["round"].iloc[-1] if len(ok) else None
    elif use == "presented":
        ok = table[table["presented"] == day]
        code = ok["round"].iloc[0] if len(ok) else None
    elif use == "council":
        ok = table[table["presented"] <= day]
        code = ok.sort_values("presented")["round"].iloc[-1] if len(ok) else None
    else:
        raise ValueError(use)
    out = {"round": code}
    for item, name in ITEMS.items():
        g = mpd[(mpd["round"] == code) & (mpd["item"] == item)] if code else mpd.iloc[:0]
        out[name] = at_horizon(g["year"].to_numpy(), g["value"].to_numpy(), day) if len(g) else np.nan
    return out
