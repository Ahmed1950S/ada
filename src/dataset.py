"""Chunk 5: one row per meeting = information set before it + targets.

Rule for every column: nothing dated later than the day before the decision.
  real-time macro   last RTD vintage on or before day d-1
  markets, FRED     last daily value on or before day d-1, at most 10 days old
  staff projections last PUBLIC round (proj_*); the round presented at the
                    meeting (or the last one before it) is stored
                    separately (projc_*) for Part C only

Written with Claude (Anthropic); see docs/ai_use.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from . import meetings, projections, svensson

RTD_COLS = ["hicp_yoy", "services_yoy", "neig_yoy", "energy_yoy", "wages_yoy", "d_unemp_12m",
            "unemp_gap_roll120", "og_okun", "gdp_yoy", "m3_yoy", "esi"]
MAX_MARKET_AGE = 10   # days; older values become missing instead of silently stale
RATES = ["dfr", "operative", "any"]


def asof(series: pd.Series, days: pd.DatetimeIndex, max_age: int = MAX_MARKET_AGE) -> np.ndarray:
    """Last value on or before each day; NaN when it is older than max_age."""
    s = series.dropna().sort_index()
    pos = s.index.searchsorted(days, side="right") - 1
    out = np.full(len(days), np.nan)
    ok = pos >= 0
    age = np.full(len(days), np.inf)
    age[ok] = (days[ok] - s.index[pos[ok]]).days
    use = ok & (age <= max_age)
    out[use] = s.to_numpy(float)[pos[use]]
    return out


def market_signals(market: pd.DataFrame) -> pd.DataFrame:
    """Slope of the AAA curve: instantaneous forward at h minus the 3-month spot.

    Why not "forward minus DFR": the money-market rate moved from MRO-like to
    DFR-like levels in October 2008 (a 1pp break in that spread), and AAA
    yields traded 20-40bp below money-market rates in many years after 2015.
    Both would look like expected rate moves. The curve's own slope avoids both. Why not
    maturities below 3 months: the ECB curve has no published point there and
    the extrapolated short end is about three times as noisy.
    """
    p = [market[f"yc_aaa_{c}"] for c in ("beta0", "beta1", "beta2", "beta3", "tau1", "tau2")]
    s3m = market["yc_aaa_sr_3m"]
    years = {"next": 0.25, "3m": 0.25, "6m": 0.5, "12m": 1.0}
    return pd.DataFrame({f"mkt_{h}": svensson.inst_forward(m, *p) - s3m for h, m in years.items()})


def overnight(market: pd.DataFrame) -> pd.Series:
    """EONIA, continued as EUR STR + 8.5bp (exact since October 2019), 5-day mean."""
    return market["eonia"].combine_first(market["estr"] + 0.085).dropna().rolling(5, min_periods=1).mean()


def market_level_signals(market: pd.DataFrame) -> pd.DataFrame:
    """Corrected market signal, added on 23 Dec 2026 AFTER the first real run.

    The registered signal (market_signals) starts from the 3-month spot rate.
    A move priced for the coming meeting is already inside that rate, so the
    registered signal misses exactly the move it should predict. Here the
    expected change is measured from the overnight rate instead:

        forward(h) - overnight - premium,    3-month spot for the next meeting

    premium = median gap between the 3-month AAA rate and the overnight rate
    over the previous 250 trading days, known on the day. It removes the slow
    drift between AAA government and money-market rates. Chosen once, no search.
    """
    d = pd.DataFrame({"over": overnight(market), "s3m": market["yc_aaa_sr_3m"]})
    p = [market[f"yc_aaa_{c}"] for c in ("beta0", "beta1", "beta2", "beta3", "tau1", "tau2")]
    d["next"] = d["s3m"]
    for h, m in {"3m": 0.25, "6m": 0.5, "12m": 1.0}.items():
        d[h] = svensson.inst_forward(m, *p)
    d = d.dropna()
    premium = (d["s3m"] - d["over"]).rolling(250, min_periods=60).median()
    return pd.DataFrame({f"mktl_{h}": d[h] - d["over"] - premium for h in C.HORIZONS})


def build(cal, key_rates, rtd, esi, fred, market, mpd=None, euribor=None) -> pd.DataFrame:
    full = meetings.decisions(cal, key_rates)              # from 1999, so persistence is right in 2001
    changes = {r: meetings.target_change(full, r) for r in RATES}
    pers = {r: meetings.persistence(full, changes[r]) for r in RATES}
    df = full[["scheduled", "dfr", "mro", "d_dfr", "d_mro"]].copy()
    df = df[df.index >= C.SAMPLE_START]
    days = df.index
    before = days - pd.Timedelta(days=1)

    # --- real-time macro: last vintage available the day before
    rtd = rtd.sort_values("vintage").set_index("vintage")
    pos = rtd.index.searchsorted(before, side="right") - 1
    if (pos < 0).any():
        raise ValueError("a meeting has no real-time vintage before it")
    row = rtd.iloc[pos]
    df["rtd_vintage"] = row.index
    df["rtd_age_days"] = (days - row.index).days
    for c in RTD_COLS:
        df[c] = row[c].to_numpy(float)
    e = esi.set_index("available_from")["esi"]
    df["esi_from_eurostat"] = df["esi"].isna().astype(int)  # latest vintage, not real-time: flagged
    df["esi"] = df["esi"].fillna(pd.Series(asof(e, before, max_age=62), index=days))

    # --- markets
    prev = before - pd.Timedelta(days=91)
    df["eurusd_3m"] = 100 * (asof(market["eurusd"], before) / asof(market["eurusd"], prev) - 1)
    df["brent_3m"] = 100 * (asof(fred["brent"], before) / asof(fred["brent"], prev) - 1)
    df["fed_rate"] = asof(fred["fed_target_mid"], before)
    df["fed_chg_3m"] = df["fed_rate"] - asof(fred["fed_target_mid"], prev)
    df["slope"] = asof(market["yc_aaa_sr_10y"] - market["yc_aaa_sr_1y"], before)
    df["ciss"] = asof(market["ciss"], before)
    for name, s in market_signals(market).items():
        df[name] = asof(s, before)
    for name, s in market_level_signals(market).items():
        df[name] = asof(s, before)
    if euribor is not None:
        for name, s in euribor.items():
            df[name] = asof(s, before)

    # --- classic Taylor rule: prescribed rate minus current DFR. A constant
    # neutral rate only shifts the estimated cutpoints, so it is left out.
    df["taylor_gap"] = df["hicp_yoy"] + 0.5 * (df["hicp_yoy"] - 2.0) + 0.5 * df["og_okun"] - df["dfr"]

    # --- staff projections
    if mpd is not None:
        table = projections.round_table(mpd["round"].unique(), full.index)
        for prefix, use in (("proj", "public"), ("projc", "council")):
            got = [projections.projections_at(mpd, table, d, use) for d in days]
            df[f"{prefix}_round"] = [g["round"] for g in got]
            df[f"{prefix}_hicp"] = [g["proj_hicp"] for g in got]
            df[f"{prefix}_gdp"] = [g["proj_gdp"] for g in got]
        df["proj_hicp_above"] = (df["proj_hicp"] - C.KINK_AT).clip(lower=0)

    # --- targets, for each definition of "the rate"
    for r in RATES:
        t = meetings.add_targets(full, changes[r], C.HORIZONS, key_rates.index.max()).loc[days]
        for h in C.HORIZONS:
            df[f"delta_{h}__{r}"] = t[f"delta_{h}"]
            df[f"end_{h}"] = t[f"end_{h}"]
        for c in pers[r]:
            df[f"{c}__{r}"] = pers[r].loc[days, c]
    return df


def select_rate(df: pd.DataFrame, rate: str) -> pd.DataFrame:
    """Keep the target and persistence columns of one definition, without suffix."""
    keep = [c for c in df.columns if "__" not in c or c.endswith(f"__{rate}")]
    return df[keep].rename(columns=lambda c: c.removesuffix(f"__{rate}"))


def to_class(x, k: int) -> np.ndarray:
    """Class index 0..k-1; -1 where the change is unknown."""
    x = np.asarray(x, float)
    y = np.searchsorted(C.CLASS_EDGES[k], np.nan_to_num(x), side="left")
    return np.where(np.isnan(x), -1, y)
