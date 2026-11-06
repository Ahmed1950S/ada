"""Chunk 3, step B: rebuild RTD vintages and real-time features.

Usage (from the project root):
    python scripts/03b_build_rtd.py            # download histories + build
    python scripts/03b_build_rtd.py --offline  # rebuild from saved raw files

Outputs (data/interim/):
  rtd_vintages_long.csv.gz      series, vintage, period, value (every vintage)
  rtd_features_by_vintage.csv   one row per vintage: features computed inside
                                that vintage, each with its period and age
Each series is downloaded twice; both copies must be byte-identical
(the API can return a truncated file with HTTP 200).
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import ecb_api, raw_store, rtd  # noqa: E402

RAW = ROOT / "data" / "raw" / "rtd"
OUT = ROOT / "data" / "interim"
WAITS = [0, 30, 60, 120]  # seconds before each attempt pair


def download_verified(name: str, key: str, session) -> str:
    """Two identical, complete downloads, or an error."""
    last_err = None
    for wait in WAITS:
        if wait:
            print(f"    retrying {name} in {wait}s ({last_err})")
            time.sleep(wait)
        try:
            a, url = ecb_api.fetch_csv("RTD", key, start=None, session=session,
                                       extra_params={"includeHistory": "true"})
            b, _ = ecb_api.fetch_csv("RTD", key, start=None, session=session,
                                     extra_params={"includeHistory": "true"})
        except ecb_api.ECBRequestError as exc:
            last_err = str(exc)
            continue
        if hashlib.sha256(a.encode()).digest() != hashlib.sha256(b.encode()).digest():
            last_err = "two downloads differ (truncated response?)"
            continue
        try:
            rtd.check_complete(a)
        except Exception as exc:  # noqa: BLE001
            last_err = f"incomplete file: {exc}"
            continue
        raw_store.save_bytes(a.encode("utf-8"), f"history_{name}", url, RAW, "csv",
                             extra={"key": f"RTD.{key}", "verified_identical_downloads": 2})
        return a
    raise ecb_api.ECBRequestError(f"{name}: no verified download ({last_err})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    session = requests.Session()
    OUT.mkdir(parents=True, exist_ok=True)

    events, failed = {}, []
    print("Revision histories")
    for name, key in rtd.RTD_SERIES.items():
        try:
            if args.offline:
                path = raw_store.latest(RAW, f"history_{name}", "csv")
                if path is None:
                    raise FileNotFoundError("no raw file")
                text = path.read_text(encoding="utf-8")
            else:
                text = download_verified(name, key, session)
            ev = rtd.parse_history(text)
        except Exception as exc:  # noqa: BLE001
            print(f"  {name:13s} FAILED {exc}")
            failed.append(name)
            continue
        events[name] = ev
        n_del = int((ev["action"] == "Delete").sum())
        print(f"  {name:13s} {len(ev):6d} events ({n_del} deletions)  "
              f"{ev['t'].min().date()} to {ev['t'].max().date()}")
    if not events:
        return 1

    days = rtd.vintage_dates(events)
    print(f"\nVintages: {len(days)}, {days[0].date()} to {days[-1].date()}")
    per_year = pd.Series([d.year for d in days]).value_counts().sort_index()
    print("per year: " + ", ".join(f"{y}:{n}" for y, n in per_year.items()))

    print("\nRebuilding vintages ...")
    long_parts, snaps_by_day = [], {d: {} for d in days}
    for name, ev in events.items():
        lv = rtd.all_vintages(ev, days)
        lv.insert(0, "series", name)
        long_parts.append(lv)
        for d, grp in lv.groupby("vintage"):
            s = pd.Series(grp["value"].to_numpy(), index=grp["period"].to_numpy())
            snaps_by_day[d][name] = rtd.to_period_index(s).sort_index()
    long = pd.concat(long_parts, ignore_index=True)
    long.to_csv(OUT / "rtd_vintages_long.csv.gz", index=False, float_format="%.10g")

    # Patch stale vintages (one rule for every series), BEFORE computing features.
    # The long table above stays unpatched: it is the RTD as published.
    print("\nPatching stale vintages (pseudo-real-time, flagged)")
    patch_log = []
    for name in events:
        freq = "Q" if name in ("gdp_real", "lci_wages") else "M"
        lag = rtd.typical_age(snaps_by_day, days, name)
        entries = rtd.patch_stale(snaps_by_day, days, name, rtd.MAX_AGE[freq], lag)
        for e in entries:
            e["lag_used"] = lag
        patch_log += entries
    plog = pd.DataFrame(patch_log)
    if len(plog):
        plog.to_csv(OUT / "rtd_patch_log.csv", index=False)
        print("  " + plog.to_string(index=False).replace("\n", "\n  "))
    else:
        print("  nothing to patch")
    pseudo = {d: set() for d in days}
    for e in patch_log:
        if e["months_filled"]:
            pseudo[e["vintage"]].add(e["series"])

    feats = pd.DataFrame([rtd.features_for_vintage(snaps_by_day[d], d, pseudo[d]) for d in days])
    feats.to_csv(OUT / "rtd_features_by_vintage.csv", index=False, float_format="%.6g")
    print(f"\nwrote {len(long):,} vintage rows and {len(feats)} feature rows")

    n_fail = len(failed)
    print("\nChecks")
    # 1. The published annual rate and our own y/y from the index agree, at
    #    every vintage where both refer to the same month. Since the two come
    #    from different series, agreement validates the vintage rebuild.
    if {"hicp_yoy", "hicp_calc_yoy"} <= set(feats.columns):
        same = feats["hicp_yoy_period"] == feats["hicp_calc_yoy_period"]
        diff = (feats.loc[same, "hicp_yoy"] - feats.loc[same, "hicp_calc_yoy"]).abs()
        worst = float(diff.max()) if len(diff) else np.nan
        status = "PASS" if len(diff) and worst <= 0.15 else "FAIL"
        n_fail += status == "FAIL"
        print(f"  {status}  HICP y/y published vs computed from the index: {len(diff)} vintages, "
              f"max gap {worst:.3f}pp (rounding allows ~0.1)")
        if status == "FAIL" and len(diff):
            worst_rows = feats.loc[diff.nlargest(3).index, ["vintage", "hicp_yoy_period", "hicp_yoy", "hicp_calc_yoy"]]
            print("        worst vintages:\n        " + worst_rows.to_string(index=False).replace("\n", "\n        "))

    # 2. Staleness of each feature across vintages.
    st = rtd.stale_report(feats)
    print("\n  Data age at each vintage (periods; months or quarters):")
    print("  " + st.to_string(index=False).replace("\n", "\n  "))
    recent = feats[feats["vintage"] >= "2015-01-01"]
    for c in [c for c in feats.columns if c.endswith("_age")]:
        freq = "Q" if feats[c.replace("_age", "_period")].astype(str).str.contains("Q").any() else "M"
        n_old = int((recent[c] > rtd.MAX_AGE[freq]).sum())
        status = "PASS" if n_old == 0 else "FAIL"
        n_fail += status == "FAIL"
        print(f"  {status}  {c[:-4]:16s} older than {rtd.MAX_AGE[freq]} {freq} in {n_old} vintages since 2015")

    # 3. The latest vintage is recent (the RTD is not updated at every meeting).
    age_days = (pd.Timestamp.today().normalize() - days[-1]).days
    status = "PASS" if age_days <= 45 else "WARN"
    print(f"\n  {status}  latest vintage {days[-1].date()} is {age_days} days old")

    # 4. Revisions are real: GDP y/y at first release vs the latest vintage.
    g = long[long["series"] == "gdp_real"]
    if len(g):
        rev = revision_summary(g)
        print(f"  INFO  GDP y/y, first release vs latest vintage, 2001-2024: "
              f"mean abs revision {rev:.2f}pp")

    # 5. Size of revisions the patch can introduce (from the RTD itself).
    for name in ("unemp", "m3_yoy"):
        if name in events:
            rs = rtd.revision_stats(long, name)
            print(f"\n  INFO  {name}: change between first release and h months later (pp)")
            print("  " + rs.round(3).to_string(index=False).replace("\n", "\n  "))

    # 6. Slack features at selected vintages (main: d_unemp_12m).
    cols = ["unemp", "d_unemp_12m", "unemp_gap_roll120", "og_okun", "unemp_pseudo_rt"]
    sl = feats.set_index("vintage")[cols]
    print("\n  Slack at selected vintages:")
    picks = ["2007-06", "2008-12", "2009-06", "2013-06", "2019-06", "2022-06", "2024-09", "2025-06", "2026-06"]
    sel = pd.concat([sl.loc[sl.index.to_period("M") == p].tail(1) for p in picks])
    print("  " + sel.round(2).to_string().replace("\n", "\n  "))

    if failed:
        print(f"\nFailed series: {failed}")
    if n_fail:
        print(f"\n{n_fail} problem(s): inspect before using the data.")
    return 1 if n_fail else 0


def revision_summary(g: pd.DataFrame) -> float:
    """Mean absolute difference between first-release and latest y/y GDP growth."""
    first, latest = {}, None
    for vint, grp in g.groupby("vintage"):
        s = pd.Series(grp["value"].to_numpy(), index=pd.PeriodIndex(grp["period"], freq="Q")).sort_index()
        yoy = 100 * (s / s.shift(4) - 1)
        last = s.index[-1]
        if last not in first and pd.notna(yoy.get(last)):
            first[last] = yoy[last]
        latest = yoy
    fr = pd.Series(first)
    common = fr.index.intersection(latest.dropna().index)
    common = [p for p in common if p.year <= 2024]
    return float((fr[common] - latest[common]).abs().mean()) if common else np.nan


if __name__ == "__main__":
    sys.exit(main())
