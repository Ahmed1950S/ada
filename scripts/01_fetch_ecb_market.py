"""Chunk 1: download ECB policy rates and market data, then build clean tables.

Usage (from the project root):
    python scripts/01_fetch_ecb_market.py            # download + build
    python scripts/01_fetch_ecb_market.py --check    # only test that every key works
    python scripts/01_fetch_ecb_market.py --offline  # rebuild from the latest raw files

Raw files:     data/raw/ecb/<name>__<UTC timestamp>.csv  (+ manifest.jsonl)
Clean tables:  data/interim/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import ecb_api, ecb_market  # noqa: E402

RAW_DIR = ROOT / "data" / "raw" / "ecb"
OUT_DIR = ROOT / "data" / "interim"


def download_all(start: str) -> dict:
    frames, failed = {}, []
    session = requests.Session()
    for name, candidates in ecb_market.SERIES.items():
        print(f"- {name:12s}", end=" ", flush=True)
        try:
            df, rec = ecb_api.fetch_first_working(name, candidates, RAW_DIR, start=start, session=session)
        except ecb_api.ECBRequestError as exc:
            print("FAILED")
            failed.append((name, str(exc)))
            continue
        frames[name] = df
        print(f"ok  {rec['key_used']}  {rec['first_period']} to {rec['last_period']}  ({rec['n_rows']} rows)")
    return frames, failed


def load_latest_raw() -> dict:
    frames = {}
    for name in ecb_market.SERIES:
        path = ecb_api.latest_raw(name, RAW_DIR)
        if path is None:
            print(f"- {name}: no raw file, skipped")
            continue
        frames[name] = ecb_api.parse_csvdata(path.read_text(encoding="utf-8"))
        print(f"- {name}: {path.name}")
    return frames


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only test the keys on recent data")
    ap.add_argument("--offline", action="store_true", help="rebuild from saved raw files")
    ap.add_argument("--start", default="1998-01-01")
    args = ap.parse_args()

    if args.check:
        print("Checking keys on recent data (nothing is saved)")
        ok = True
        for name, candidates in ecb_market.SERIES.items():
            start = ecb_market.CHECK_START.get(name, ecb_market.CHECK_START_DEFAULT)
            for flow, key in candidates:
                try:
                    text, _ = ecb_api.fetch_csv(flow, key, start=start)
                    parsed = ecb_api.parse_csvdata(text)
                    print(
                        f"  OK    {name:12s} {flow}/{key}  ({len(parsed)} rows, "
                        f"{parsed['TIME_PERIOD'].min()} to {parsed['TIME_PERIOD'].max()})"
                    )
                    break
                except ecb_api.ECBRequestError as exc:
                    print(f"  miss  {name:12s} {flow}/{key}: {exc}")
            else:
                ok = False
        return 0 if ok else 1

    print("Loading raw files" if args.offline else f"Downloading from {ecb_api.BASE_URL}")
    if args.offline:
        frames, failed = load_latest_raw(), []
    else:
        frames, failed = download_all(args.start)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report: dict = {"failed_downloads": failed}

    if "key_rates" in frames:
        daily, changes, mro_check = ecb_market.build_key_rates(frames["key_rates"])
        daily.to_csv(OUT_DIR / "key_rates_daily.csv", float_format="%.4f")
        changes.to_csv(OUT_DIR / "rate_changes.csv", float_format="%.4f")
        report["mro_check"] = mro_check
        print(f"\nKey rates: {len(daily)} days, {len(changes) - 1} effective-date changes")
    else:
        daily = None

    market = ecb_market.build_market(frames)
    market.to_csv(OUT_DIR / "market_daily.csv", float_format="%.6f")
    report["svensson_check_aaa"] = ecb_market.svensson_check(market, "aaa")
    report["svensson_check_all"] = ecb_market.svensson_check(market, "all")

    print("\nCoverage")
    tables = [ecb_market.coverage(market)]
    if daily is not None:
        tables.append(ecb_market.coverage(daily))
    print(pd.concat(tables, ignore_index=True).to_string(index=False))

    print("\nSanity checks")
    n_fail = 0
    if daily is not None:
        for status, msg in ecb_market.sanity_checks(daily, market):
            print(f"  {status:4s}  {msg}")
            n_fail += status == "FAIL"
    report["sanity_failures"] = n_fail
    print(f"\nMRO cross-check: {report.get('mro_check')}")
    print(f"Svensson refit (AAA): {report['svensson_check_aaa']}")
    print(f"Svensson refit (all): {report['svensson_check_all']}")

    (OUT_DIR / "ecb_market_report.json").write_text(json.dumps(report, indent=2, default=str))
    if failed:
        print("\nFailed downloads:")
        for name, err in failed:
            print(f"  {name}: {err}")
    if n_fail:
        print(f"\n{n_fail} sanity check(s) failed: inspect before using the data.")
    return 1 if (failed or n_fail) else 0


if __name__ == "__main__":
    sys.exit(main())
