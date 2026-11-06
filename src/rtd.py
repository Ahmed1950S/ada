"""Chunk 3: rebuild ECB Real-Time Database (RTD) vintages from the API's
revision history, then compute features INSIDE each vintage.

How the history works (from the probe of 4 Nov 2026)
----------------------------------------------------
includeHistory=true returns one row per publication event:
  ACTION = Replace  -> value published, time stamp in VALID_FROM
  ACTION = Delete   -> period removed,  time stamp in VALID_TO
Vintages are the freeze days before Governing Council meetings, from
3 Jan 2001. The state of a series at vintage v = for every period, its
latest event at or before the end of day v; a period whose latest event is
a Delete has no value.

Pitfalls handled here
---------------------
* Same-day re-sends: on some days the ECB deleted and re-sent most values
  one second apart. Events are ordered by their full time stamp and a
  vintage is the state at the END of its day, so these days come out right.
* Truncated responses: the API sometimes returns a cut-off file with HTTP
  200. Each series is downloaded twice and must be byte-identical.
* One series per request: multi-series requests drop the deletions.
* Rebasing: index levels change base between vintages (e.g. 2015=100 to
  2025=100). Growth rates are therefore computed within one vintage only.
* Number parsing: Python float() (correctly rounded) instead of pandas'
  fast parser, which differs in the last digit for some values.
"""
from __future__ import annotations

import io

import numpy as np
import pandas as pd

LOCAL_TZ = "Europe/Berlin"  # Frankfurt; vintage dates are local dates

# name -> RTD key without the "RTD." prefix. All verified current in the
# catalogue of 4 Nov 2026 (last observation 2026-07 or later; GDP/LCI 2026-Q2).
RTD_SERIES = {
    "hicp_yoy": "M.S0.N.P_C_OV.A",        # HICP total, annual rate (published)
    "hicp_idx": "M.S0.N.P_C_OV.X",        # HICP total, index
    "energy_idx": "M.S0.N.P_C_NRGY.X",
    "food_idx": "M.S0.N.P_C_FOOD.X",
    "services_idx": "M.S0.N.P_C_SERV.X",
    "neig_idx": "M.S0.N.P_C_IGXE.X",      # non-energy industrial goods
    "unemp": "M.S0.S.L_UNETO.F",          # unemployment rate, 15-74
    "gdp_real": "Q.S0.S.G_GDPM_TO_C.E",   # GDP volume
    "lci_wages": "Q.S0.W.L_HW_WXAFG.X",   # labour cost index, wages and salaries
    "m3_yoy": "M.S0.Y.M_M3BM_V_NC.A",     # M3 annual growth
    "esi": "M.S0.S.Y_ESIND.F",            # economic sentiment indicator
}
# Not used, and why (catalogue of 4 Nov 2026):
#   M.S0.N.P_C_XEFUN.X  HICP ex energy & unprocessed food: stops 2025-05
#   M.S0.N.P_OILBR.E    Brent: stops 2024-11 (FRED Brent is used, never revised)

# Index series -> name of the y/y rate computed inside each vintage.
# hicp_calc_yoy duplicates the published hicp_yoy on purpose: their agreement
# validates the whole vintage rebuild.
YOY_FEATURES = {
    "hicp_idx": "hicp_calc_yoy",
    "energy_idx": "energy_yoy",
    "food_idx": "food_yoy",
    "services_idx": "services_yoy",
    "neig_idx": "neig_yoy",
    "gdp_real": "gdp_yoy",
    "lci_wages": "wages_yoy",
}

# Maximum data age at a vintage, in periods, before a value counts as stale.
MAX_AGE = {"M": 3, "Q": 2}


# ---------------------------------------------------------------------------
# Parsing the history
# ---------------------------------------------------------------------------
def parse_history(text: str) -> pd.DataFrame:
    """includeHistory csvdata -> events: period, value, action, t (UTC), status."""
    df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False, na_values=[""])
    need = {"TIME_PERIOD", "OBS_VALUE", "ACTION", "VALID_FROM"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"history file lacks columns {sorted(missing)}")
    action = df["ACTION"].str.strip()
    bad = set(action.unique()) - {"Replace", "Delete"}
    if bad:
        raise ValueError(f"unknown ACTION values {bad}")
    stamp = df["VALID_FROM"]
    if "VALID_TO" in df:
        stamp = stamp.where(action != "Delete", df["VALID_TO"].fillna(df["VALID_FROM"]))
    t = pd.to_datetime(stamp, utc=True, format="ISO8601")
    if t.isna().any():
        raise ValueError(f"{int(t.isna().sum())} events without a time stamp")
    value = df["OBS_VALUE"].map(lambda x: float(x) if isinstance(x, str) and x.strip() else np.nan)
    ev = pd.DataFrame({
        "period": df["TIME_PERIOD"].str.strip(),
        "value": value,
        "action": action,
        "t": t,
        "status": df.get("OBS_STATUS", pd.Series(index=df.index, dtype=str)),
    })
    return ev.sort_values(["t"], kind="mergesort").reset_index(drop=True)


def check_complete(text: str) -> None:
    """Reject a truncated file: every line must have the header's field count."""
    df = pd.read_csv(io.StringIO(text), dtype=str)  # raises on ragged rows
    if df.empty:
        raise ValueError("empty history")
    if df["ACTION"].isna().any() or df["VALID_FROM"].isna().all():
        raise ValueError("rows without ACTION or time stamps: file looks truncated")


def vintage_dates(events_by_series: dict[str, pd.DataFrame]) -> list[pd.Timestamp]:
    """All local dates on which any series changed."""
    days = set()
    for ev in events_by_series.values():
        days.update(ev["t"].dt.tz_convert(LOCAL_TZ).dt.normalize().dt.tz_localize(None).unique())
    return sorted(days)


def end_of_day_utc(day: pd.Timestamp) -> pd.Timestamp:
    return (pd.Timestamp(day).tz_localize(LOCAL_TZ) + pd.Timedelta(days=1)).tz_convert("UTC")


def snapshot(events: pd.DataFrame, day: pd.Timestamp) -> pd.Series:
    """State of one series at the end of local `day`: period -> value."""
    upto = events[events["t"] < end_of_day_utc(day)]
    if upto.empty:
        return pd.Series(dtype=float)
    last = upto.groupby("period", sort=False).tail(1)  # events are time-sorted
    last = last[last["action"] == "Replace"]
    s = pd.Series(last["value"].to_numpy(), index=last["period"].to_numpy(), dtype=float)
    return to_period_index(s).sort_index()


def to_period_index(s: pd.Series) -> pd.Series:
    idx = [str(p) for p in s.index]
    freq = "Q" if any("Q" in p for p in idx) else "M"
    s = s.copy()
    s.index = pd.PeriodIndex(idx, freq=freq)
    return s


def all_vintages(events: pd.DataFrame, days: list[pd.Timestamp]) -> pd.DataFrame:
    """Long table: vintage, period, value, for every vintage day."""
    rows = []
    for day in days:
        s = snapshot(events, day)
        if len(s):
            rows.append(pd.DataFrame({"vintage": day, "period": s.index.astype(str), "value": s.to_numpy()}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["vintage", "period", "value"])


# ---------------------------------------------------------------------------
# Slack measures (computed on ONE vintage's data)
# ---------------------------------------------------------------------------
# Decided 4 Nov 2026 (pre-registration):
#   main slack     d_unemp_12m: 12-month change in the unemployment rate. Needs
#                  no natural-rate estimate (Orphanides-Williams difference-rule
#                  logic); real-time robust.
#   robustness     unemp_gap_roll120: unemployment minus its 10-year mean.
#                  Tracks the cycle but carries a drifting level bias.
#   benchmark 2    og_okun = -OKUN * unemp_gap_roll120, an output-gap
#                  equivalent for the classic Taylor rule, which needs a level gap.
#   dropped        HP-filter gap: no cyclical information in this data
#                  (correlation +0.01 with the AMECO output gap, 2011-2026
#                  excluding 2020-21).
OKUN = 2.0  # output gap ~ -2 x unemployment gap (textbook); pre-register


def d_unemp(u: pd.Series, months: int = 12) -> float:
    """Change in the unemployment rate over `months`, inside one vintage."""
    s = u.dropna()
    if s.empty:
        return np.nan
    last = s.index[-1]
    prev = last - months
    return float(s[last] - s[prev]) if prev in s.index else np.nan


def unemployment_gap_roll(u: pd.Series, window: int = 120, start="1995-01") -> float:
    """Last value minus the mean of the last `window` months, inside one vintage."""
    s = u.dropna()
    s = s[s.index >= pd.Period(start, "M")]
    if len(s) < 24:
        return np.nan
    return float(s.iloc[-1] - s.iloc[-window:].mean())


# ---------------------------------------------------------------------------
# Patching stale vintages
# ---------------------------------------------------------------------------
def months_between(day: pd.Timestamp, period: pd.Period) -> int:
    return (pd.Period(day, period.freqstr[0]) - period).n


def typical_age(snaps_by_day: dict, days: list, name: str, since="2015-01-01") -> int:
    """Median age (in periods) of the last observation at vintages since `since`:
    the normal publication lag of this series in the RTD."""
    ages = [months_between(d, snaps_by_day[d][name].index[-1])
            for d in days if d >= pd.Timestamp(since) and len(snaps_by_day[d].get(name, []))]
    return int(np.median(ages)) if ages else 0


def patch_stale(snaps_by_day: dict, days: list, name: str, max_age: int, lag: int) -> list[dict]:
    """Fill stale vintages of one series from the next non-stale vintage.

    For a vintage v whose last observation is older than `max_age`, take the
    first later vintage w that is not stale and append its values for the
    periods after v's last period, up to month(v) - `lag` (what would normally
    have been published by v). v's own values are kept as they are. The
    appended values contain revisions made between v and w: this is
    pseudo-real-time, and is flagged. Modifies snaps_by_day in place.
    """
    log = []
    ordered = sorted(days)
    for i, v in enumerate(ordered):
        s = snaps_by_day[v].get(name)
        if s is None or not len(s):
            continue
        last = s.index[-1]
        age = months_between(v, last)
        if age <= max_age:
            continue
        w = next((d for d in ordered[i + 1:]
                  if len(snaps_by_day[d].get(name, [])) and
                  months_between(d, snaps_by_day[d][name].index[-1]) <= max_age), None)
        if w is None:
            log.append({"series": name, "vintage": v, "age_before": age, "source_vintage": None, "months_filled": 0})
            continue
        cutoff = pd.Period(v, last.freqstr[0]) - lag
        src = snaps_by_day[w][name]
        fill = src[(src.index > last) & (src.index <= cutoff)]
        snaps_by_day[v][name] = pd.concat([s, fill]).sort_index()
        log.append({"series": name, "vintage": v, "age_before": age, "source_vintage": w,
                    "months_filled": len(fill), "age_after": months_between(v, snaps_by_day[v][name].index[-1])})
    return log


def revision_stats(long: pd.DataFrame, series: str, horizons=(3, 6, 12)) -> pd.DataFrame:
    """How much a value changes between its first release and h months later.

    Uses the rebuilt vintages: for each period, its value in the first vintage
    that contains it, and in the first vintage at least h months after that.
    This is the size of the error the stale-vintage patch can introduce.
    """
    g = long[long["series"] == series].copy()
    g["vintage"] = pd.to_datetime(g["vintage"])
    g = g.sort_values(["period", "vintage"])
    by_period = {p: grp for p, grp in g.groupby("period", sort=False)}
    rows = []
    for h in horizons:
        diffs = []
        for grp in by_period.values():
            v0, x0 = grp["vintage"].iloc[0], grp["value"].iloc[0]
            later = grp[grp["vintage"] >= v0 + pd.DateOffset(months=h)]
            if len(later):
                diffs.append(later["value"].iloc[0] - x0)
        d = pd.Series(diffs, dtype=float)
        rows.append({"horizon_months": h, "n": len(d), "mean": d.mean(), "mean_abs": d.abs().mean(),
                     "p90_abs": d.abs().quantile(0.9) if len(d) else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Features per vintage
# ---------------------------------------------------------------------------
def _yoy(s: pd.Series) -> tuple[float, str | None]:
    """Year-on-year growth (%) of the last period, inside one vintage."""
    s = s.dropna()
    if s.empty:
        return np.nan, None
    lag = 12 if s.index.freqstr.startswith("M") else 4
    last = s.index[-1]
    prev = last - lag
    if prev not in s.index or s[prev] == 0:
        return np.nan, str(last)
    return float(100 * (s[last] / s[prev] - 1)), str(last)


def _age(period: str | None, day: pd.Timestamp) -> float:
    """Periods between the last observation and the vintage day."""
    if period is None:
        return np.nan
    p = pd.Period(period)
    now = pd.Period(day, p.freqstr[0])
    return float((now - p).n)


def features_for_vintage(snaps: dict[str, pd.Series], day: pd.Timestamp,
                         pseudo: set[str] | None = None) -> dict:
    """All features at one vintage. `pseudo` names the series patched at this
    vintage (flagged as pseudo-real-time)."""
    row = {"vintage": day}
    pseudo = pseudo or set()

    def last(name):
        s = snaps.get(name, pd.Series(dtype=float)).dropna()
        return (float(s.iloc[-1]), str(s.index[-1])) if len(s) else (np.nan, None)

    for name in ("hicp_yoy", "unemp", "m3_yoy", "esi"):
        v, p = last(name)
        row[name], row[f"{name}_period"], row[f"{name}_age"] = v, p, _age(p, day)
    for name, out in YOY_FEATURES.items():
        v, p = _yoy(snaps.get(name, pd.Series(dtype=float)))
        row[out], row[f"{out}_period"], row[f"{out}_age"] = v, p, _age(p, day)
    u = snaps.get("unemp", pd.Series(dtype=float))
    row["d_unemp_12m"] = d_unemp(u, 12) if len(u) else np.nan
    row["unemp_gap_roll120"] = unemployment_gap_roll(u) if len(u) else np.nan
    row["og_okun"] = -OKUN * row["unemp_gap_roll120"]
    for name in RTD_SERIES:
        row[f"{name}_pseudo_rt"] = name in pseudo
    return row


def stale_report(features: pd.DataFrame) -> pd.DataFrame:
    """Share of vintages where a feature is older than MAX_AGE."""
    out = []
    for c in [c for c in features.columns if c.endswith("_age")]:
        per = features[c.replace("_age", "_period")].dropna()
        freq = "Q" if per.astype(str).str.contains("Q").any() else "M"
        too_old = (features[c] > MAX_AGE[freq]).sum()
        out.append({"feature": c[:-4], "max_age": features[c].max(), "vintages_stale": int(too_old)})
    return pd.DataFrame(out)
