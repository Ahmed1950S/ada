"""Chunk 4: Governing Council decision calendar and what was decided.

The ECB rate series record EFFECTIVE dates. Each change is assigned to the
latest decision on or before its effective date, and all changes assigned to
the same decision are added up. The sum matters for 8 October 2008: the DFR
went 3.25 -> 2.75 (8 Oct) -> 3.25 (9 Oct), i.e. no change, while the MRO was
cut by 50bp with effect from 15 October.

Written with Claude (Anthropic); see docs/ai_use.md.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

INDEX_URL = "https://www.ecb.europa.eu/press/govcdec/mopo/{year}/html/index_include.en.html"
MAX_LAG_DAYS = 7   # longest gap between a decision and its effective date since 2001


def parse_index(html: str, year: int) -> list[str]:
    """Dates of 'Monetary policy decisions' press releases on one yearly page."""
    out = set()
    for block in re.split(r"<dt\b", html, flags=re.I)[1:]:
        date = re.search(r'isodate="(\d{4}-\d{2}-\d{2})"', block, flags=re.I)
        # match the title link: some <dd> tags are never closed on the ECB pages
        title = re.search(r'class="title"><a\s[^>]*>\s*monetary policy decisions\s*</a>', block, flags=re.I)
        if date and title and date.group(1)[:4] == str(year):
            out.add(date.group(1))
    return sorted(out)


def load_calendar(path) -> pd.DataFrame:
    cal = pd.read_csv(path, parse_dates=["decision_date"])
    if cal["decision_date"].duplicated().any() or not cal["decision_date"].is_monotonic_increasing:
        raise ValueError("calendar has duplicate or unsorted dates")
    return cal


def decisions(cal: pd.DataFrame, key_rates: pd.DataFrame) -> pd.DataFrame:
    """One row per decision: DFR before, change in DFR and MRO, outcome known?"""
    d = cal.set_index("decision_date").copy()
    chg = key_rates[["DFR", "MRO"]].diff()
    chg = chg[(chg.abs() > 1e-9).any(axis=1)]
    chg = chg[chg.index >= d.index[0]]
    pos = d.index.searchsorted(chg.index, side="right") - 1
    lag = (chg.index - d.index[pos]).days
    if (lag > MAX_LAG_DAYS).any():
        raise ValueError(f"rate change too long after any decision: {list(chg.index[lag > MAX_LAG_DAYS])}")
    summed = chg.groupby(d.index[pos]).sum().reindex(d.index)
    known = summed["DFR"].notna() | (d.index + pd.Timedelta(days=MAX_LAG_DAYS) <= key_rates.index.max())
    d["d_dfr"] = summed["DFR"].fillna(0.0).where(known).round(4)
    d["d_mro"] = summed["MRO"].fillna(0.0).where(known).round(4)
    # rate in force after the previous decision; no decision falls between a
    # decision and its effective date in our sample except in October 2008.
    start = key_rates["DFR"].asof(d.index[0] - pd.Timedelta(days=1))
    d["dfr"] = (start + d["d_dfr"].fillna(0.0).cumsum().shift(fill_value=0.0)).round(4)
    d["mro"] = (key_rates["MRO"].asof(d.index[0] - pd.Timedelta(days=1))
                + d["d_mro"].fillna(0.0).cumsum().shift(fill_value=0.0)).round(4)
    return d


def target_change(d: pd.DataFrame, rate: str) -> pd.Series:
    """Per-decision change of the target rate (see TARGET_RATE in config.py)."""
    if rate == "dfr":
        return d["d_dfr"]
    if rate == "operative":
        return d["d_mro"].where(d.index <= pd.Timestamp("2008-10-08"), d["d_dfr"])
    if rate == "any":
        return d["d_dfr"].where(d["d_dfr"].abs() > 1e-9, d["d_mro"])
    raise ValueError(rate)


def add_targets(d: pd.DataFrame, change: pd.Series, horizons: dict, data_end) -> pd.DataFrame:
    """delta_<h>: change decided in [meeting, meeting + h]; end_<h>: the day on
    which it is fully known. NaN when the window is not over yet."""
    out = pd.DataFrame(index=d.index)
    unknown = change.index[change.isna()]
    known_to = pd.Timestamp(data_end)          # last day covered by the rate series
    if len(unknown):
        known_to = min(known_to, unknown[0] - pd.Timedelta(days=1))
    x = change.fillna(0.0).to_numpy()
    cum = x.cumsum()
    for name, months in horizons.items():
        end = d.index if months is None else d.index + pd.DateOffset(months=months)
        upto = d.index.searchsorted(end, side="right") - 1
        delta = cum[upto] - cum + x            # includes the decision of the meeting itself
        done = change.notna().to_numpy() if months is None else np.asarray(end <= known_to)
        out[f"delta_{name}"] = np.where(done, delta.round(4), np.nan)
        out[f"end_{name}"] = end
    return out


def persistence(d: pd.DataFrame, change: pd.Series) -> pd.DataFrame:
    """Months since the last move and its sign, known BEFORE each decision."""
    rows, last_day, last_sign = [], pd.NaT, np.nan
    for day, x in change.items():
        months = (day - last_day).days / 30.4375 if pd.notna(last_day) else np.nan
        rows.append({"months_since_move": months, "last_move_sign": last_sign})
        if pd.notna(x) and abs(x) > 1e-9:
            last_day, last_sign = day, float(np.sign(x))
    return pd.DataFrame(rows, index=d.index)
