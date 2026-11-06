"""Chunk 1: ECB policy rates and market data.

Everything in this chunk is market or policy data that is NOT revised after
publication, so the latest download is also the real-time value. Revised
macro data (HICP, GDP, unemployment, M3, wages) comes from the Real-Time
Database in chunk 2, never from here.

Outputs (data/interim/):
  key_rates_daily.csv   DFR, MRO, MLF on every calendar day (step function)
  rate_changes.csv      one row per EFFECTIVE date of a change
  market_daily.csv      EONIA, EUR STR, EUR/USD, CISS, yield-curve parameters
                        and published spot rates, business days, NOT filled

Two traps this file handles explicitly
--------------------------------------
1. Effective date vs decision date. The key-rate series record the date a
   change takes effect (often the Wednesday after the meeting), not the
   meeting date. rate_changes.csv is therefore NOT a list of decisions;
   matching each change to the meeting that decided it is done with the
   meeting calendar (chunk 5).
2. The MRO regime. From June 2000 to October 2008 the MRO was a variable-rate
   tender with a minimum bid rate; before and after, a fixed rate. The ECB
   publishes these as separate series. We use the ECB's combined series
   (MRR_RT) and cross-check it against our own merge of the two regimes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import svensson

# ---------------------------------------------------------------------------
# What to download. Each entry: name -> list of (flow, key) candidates.
# Multiple series in one key use "+" (an OR in the SDMX key syntax).
# ---------------------------------------------------------------------------
YC_PARAMS = ["BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"]
YC_SPOTS = ["SR_3M", "SR_1Y", "SR_2Y", "SR_10Y"]

SERIES: dict[str, list[tuple[str, str]]] = {
    "key_rates": [("FM", "D.U2.EUR.4F.KR.DFR+MRR_FR+MRR_MBR+MRR_RT+MLFR.LEV")],
    # EONIA: the daily FM series is the usual home; the EON dataset is a fallback.
    "eonia": [
        ("FM", "D.U2.EUR.4F.MM.EONIA.HSTA"),
        ("EON", "D.EONIA_TO.RATE"),
    ],
    "estr": [("EST", "B.EU000A2X2A25.WT")],
    "eurusd": [("EXR", "D.USD.EUR.SP00.A")],
    "yield_curve": [
        ("YC", "B.U2.EUR.4F.G_N_A+G_N_C.SV_C_YM." + "+".join(YC_PARAMS + YC_SPOTS))
    ],
    # Euro area CISS: the "new" CISS first, the original as fallback.
    "ciss": [
        ("CISS", "D.U2.Z0Z.4F.EC.SS_CIN.IDX"),
        ("CISS", "D.U2.Z0Z.4F.EC.SS_CI.IDX"),
    ],
}

CURVE_NAMES = {"G_N_A": "aaa", "G_N_C": "all"}

# Window used by --check. Must fall inside each series' lifetime:
# EONIA was discontinued on 3 January 2022.
CHECK_START_DEFAULT = "2026-01-01"
CHECK_START = {"eonia": "2021-06-01"}


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def wide(long: pd.DataFrame, colname) -> pd.DataFrame:
    """Long ECB frame -> date-indexed wide frame; colname(KEY) names columns."""
    df = long.dropna(subset=["OBS_VALUE"]).copy()
    df["date"] = pd.to_datetime(df["TIME_PERIOD"])
    df["col"] = df["KEY"].map(colname)
    out = df.pivot_table(index="date", columns="col", values="OBS_VALUE", aggfunc="last")
    out.columns.name = None
    return out.sort_index()


def change_log(series: pd.Series) -> pd.Series:
    """Keep only the dates where the value differs from the previous one."""
    s = series.dropna().sort_index()
    return s[s.ne(s.shift())]


def to_daily_step(series: pd.Series, start, end) -> pd.Series:
    """Step function on every calendar day from a change log (or any sparse series)."""
    idx = pd.date_range(start, end, freq="D")
    log = change_log(series)
    return log.reindex(log.index.union(idx)).ffill().reindex(idx)


# ---------------------------------------------------------------------------
# Key rates
# ---------------------------------------------------------------------------
def build_key_rates(long: pd.DataFrame, end=None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Returns (daily table, change log on effective dates, MRO cross-check)."""
    w = wide(long, lambda k: k.split(".")[6])  # FM.D.U2.EUR.4F.KR.<ITEM>.LEV
    end = pd.Timestamp(end) if end is not None else max(w.index.max(), pd.Timestamp.today().normalize())
    start = pd.Timestamp("1999-01-01")
    if w.index.min() > start:
        start = w.index.min()

    daily = pd.DataFrame(index=pd.date_range(start, end, freq="D"))
    daily.index.name = "date"
    for item, col in [("DFR", "DFR"), ("MLFR", "MLF")]:
        if item in w:
            daily[col] = to_daily_step(w[item], start, end)

    # MRO: merge the two regimes at the level of change logs, then step.
    pieces = [change_log(w[c]) for c in ("MRR_FR", "MRR_MBR") if c in w]
    merged = pd.concat(pieces).sort_index() if pieces else pd.Series(dtype=float)
    merged = merged[~merged.index.duplicated(keep="last")]
    mro_merged = to_daily_step(merged, start, end) if len(merged) else None

    check: dict = {}
    if "MRR_RT" in w:
        daily["MRO"] = to_daily_step(w["MRR_RT"], start, end)
        if mro_merged is not None:
            diff = (daily["MRO"] - mro_merged).abs()
            bad = diff[diff > 1e-9]
            check = {
                "mro_source": "MRR_RT (ECB combined series)",
                "days_differing_from_own_merge": int(bad.size),
                "first_differing_dates": [d.date().isoformat() for d in bad.index[:5]],
            }
    elif mro_merged is not None:
        daily["MRO"] = mro_merged
        check = {"mro_source": "own merge of MRR_FR and MRR_MBR (MRR_RT missing)"}

    cols = [c for c in ("DFR", "MRO", "MLF") if c in daily]
    daily = daily[cols]
    changed = daily.ne(daily.shift()).any(axis=1)
    changed.iloc[0] = True
    changes = daily[changed].copy()
    for c in cols:
        changes[f"d{c}"] = changes[c].diff()
    changes.index.name = "effective_date"
    return daily, changes, check


# ---------------------------------------------------------------------------
# Market data
# ---------------------------------------------------------------------------
def yc_colname(key: str) -> str:
    # YC.B.U2.EUR.4F.<CURVE>.SV_C_YM.<ITEM>
    parts = key.split(".")
    return f"yc_{CURVE_NAMES.get(parts[5], parts[5])}_{parts[7].lower()}"


def build_market(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Merge the daily market series on their own dates. No filling here:
    filling with publication lags happens when the information set is built."""
    parts = []
    single = {"eonia": "eonia", "estr": "estr", "eurusd": "eurusd", "ciss": "ciss"}
    for name, col in single.items():
        if name in frames:
            w = wide(frames[name], lambda k, c=col: c)
            parts.append(w)
    if "yield_curve" in frames:
        parts.append(wide(frames["yield_curve"], yc_colname))
    market = pd.concat(parts, axis=1, sort=True)
    market.index.name = "date"
    return market


def svensson_check(market: pd.DataFrame, curve: str = "aaa") -> dict:
    """Recompute the published spot rates from the parameters.

    A large error means the parameters were mapped to the wrong columns,
    which would silently corrupt every forward rate used in benchmark 6.
    """
    pcols = [f"yc_{curve}_{p.lower()}" for p in YC_PARAMS]
    if not all(c in market for c in pcols):
        return {"status": "skipped: parameters missing"}
    out, bad_days = {}, set()
    for spot_col, m in [("sr_3m", 0.25), ("sr_1y", 1.0), ("sr_2y", 2.0), ("sr_10y", 10.0)]:
        col = f"yc_{curve}_{spot_col}"
        if col not in market:
            continue
        sub = market[pcols + [col]].dropna()
        if sub.empty:
            continue
        fitted = svensson.spot(m, *[sub[c].to_numpy() for c in pcols])
        err = np.abs(fitted - sub[col].to_numpy())
        out[col] = float(np.max(err))
        bad_days.update(sub.index[err > SVENSSON_TOL_PP])
    return {
        "max_abs_error_pp": out,
        f"days_above_{SVENSSON_TOL_PP}pp": sorted(d.date().isoformat() for d in bad_days),
    }


# Below 0.1bp the gap is rounding noise in the published spot rates.
# Known exception (download of 4 Nov 2026): AAA curve on 2022-06-23, ~1bp,
# parameters and published spot rates disagree. Not a pre-meeting day.
SVENSSON_TOL_PP = 0.001


# ---------------------------------------------------------------------------
# Sanity checks against the public record (effective-date values)
# ---------------------------------------------------------------------------
# Dates are chosen away from change dates. A FAIL means either a parsing bug
# or a wrong expectation here: investigate before using the data.
EXPECTED_RATES = [
    ("2004-01-15", "MRO", 2.00, "variable-rate tender era (minimum bid rate)"),
    ("2008-11-01", "DFR", 3.25, "after 8 Oct 2008 cut, corridor narrowed"),
    ("2008-11-01", "MRO", 3.75, "fixed-rate full allotment from 15 Oct 2008"),
    ("2014-07-01", "DFR", -0.10, "first negative DFR"),
    ("2019-10-15", "DFR", -0.50, "September 2019 package"),
    ("2022-08-15", "DFR", 0.00, "first hike of 2022"),
    ("2023-10-15", "DFR", 4.00, "peak"),
    ("2025-08-01", "DFR", 2.00, "after June 2025 cut"),
    ("2026-10-01", "DFR", 2.50, "after 10 Sep 2026 hike (from the action plan)"),
    ("2026-10-01", "MRO", 2.65, "DFR + 15bp since Sep 2024"),
    ("2026-10-01", "MLF", 2.90, "MRO + 25bp"),
]


def sanity_checks(daily: pd.DataFrame, market: pd.DataFrame) -> list[tuple[str, str]]:
    results = []
    for date, col, expected, why in EXPECTED_RATES:
        ts = pd.Timestamp(date)
        if col not in daily or ts not in daily.index:
            results.append(("SKIP", f"{col} on {date}: not in data"))
            continue
        got = daily.at[ts, col]
        ok = abs(got - expected) < 1e-9
        results.append(("PASS" if ok else "FAIL", f"{col} on {date} = {got:.2f}, expected {expected:.2f} ({why})"))

    # EONIA was EUR STR + 8.5bp exactly from 2 Oct 2019 to 3 Jan 2022.
    if {"eonia", "estr"} <= set(market.columns):
        win = market.loc["2019-10-02":"2021-12-31", ["eonia", "estr"]].dropna()
        if len(win):
            spread = win["eonia"] - win["estr"]
            dev = float((spread - 0.085).abs().max())
            ok = dev < 1e-6
            results.append((
                "PASS" if ok else "FAIL",
                f"EONIA - EUR STR = 8.5bp on {len(win)} days (max deviation {dev:.6f}pp)",
            ))
    # DFR <= MRO <= MLF every day.
    if {"DFR", "MRO", "MLF"} <= set(daily.columns):
        d = daily.dropna()
        n_bad = int(((d["DFR"] > d["MRO"]) | (d["MRO"] > d["MLF"])).sum())
        results.append(("PASS" if n_bad == 0 else "FAIL", f"DFR <= MRO <= MLF on all days ({n_bad} violations)"))
    return results


def coverage(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in df.columns:
        s = df[c].dropna()
        rows.append({
            "column": c,
            "first": s.index.min().date() if len(s) else None,
            "last": s.index.max().date() if len(s) else None,
            "n_obs": int(s.size),
        })
    return pd.DataFrame(rows)
