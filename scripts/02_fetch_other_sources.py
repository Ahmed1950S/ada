"""Chunk 2: FRED (oil, Fed funds), Eurostat ESI, AMECO output-gap vintages.

Usage (from the project root):
    python scripts/02_fetch_other_sources.py                 # everything
    python scripts/02_fetch_other_sources.py --only fred esi # skip AMECO
    python scripts/02_fetch_other_sources.py --offline       # rebuild from raw files
    python scripts/02_fetch_other_sources.py --list-archive  # compare AMECO archive page with our vintage table

AMECO downloads one full zip per vintage (36 vintages, several hundred MB in
total). Only the extracted euro-area output-gap rows are kept, plus the zip's
SHA-256 in the manifest; add --keep-zips to keep the zips too.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import other_sources as osrc  # noqa: E402
from src import raw_store  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "interim"


def print_checks(title, results):
    print(f"\n{title}")
    for status, msg in results:
        print(f"  {status:4s}  {msg}")
    return sum(s == "FAIL" for s, _ in results)


def run_fred(offline: bool, session) -> int:
    # One request per series: simple two-column files, no guessing at the
    # layout FRED uses for multi-series downloads.
    raw_dir = RAW / "fred"
    parts = []
    for sid in osrc.FRED_SERIES:
        name = f"fred_{sid}"
        if offline:
            path = raw_store.latest(raw_dir, name, "csv")
            if path is None:
                print(f"  {sid}: no raw file"); continue
            text = path.read_text(encoding="utf-8")
        else:
            try:
                resp = raw_store.http_get(osrc.FRED_URL, params={"id": sid}, session=session)
            except raw_store.DownloadError as exc:
                print(f"  {sid}: FAILED {exc}"); continue
            raw_store.save_bytes(resp.content, name, resp.url, raw_dir, "csv")
            text = resp.text
        try:
            parts.append(osrc.parse_fred_csv(text, expect=sid))
        except ValueError as exc:
            print(f"  {sid}: cannot parse ({exc}). First lines of the raw file:")
            print("    " + "\n    ".join(text.splitlines()[:5]))
    if not parts:
        print("FRED: nothing parsed"); return 1
    df = osrc.build_fred(pd.concat(parts, axis=1, sort=True))
    df.to_csv(OUT_DIR / "fred_daily.csv", float_format="%.4f")
    for c in [c for c in df.columns if c != "available_from"]:
        s = df[c].dropna()
        print(f"  {c:18s} {s.index.min().date()} to {s.index.max().date()}  ({len(s)} obs)")
    return print_checks("FRED checks", osrc.fred_checks(df))


def run_esi(offline: bool, session) -> int:
    raw_dir = RAW / "eurostat"
    if offline:
        path = raw_store.latest(raw_dir, "esi", "json")
        if path is None:
            print("ESI: no raw file"); return 1
        js, geo = json.loads(path.read_text(encoding="utf-8")), "(from raw file)"
    else:
        # Try every euro-area code and keep the one with the most recent data:
        # the aggregate changes when a country joins (EA20 -> EA21 in 2026).
        url = osrc.EUROSTAT_URL.format(dataset=osrc.ESI_DATASET)
        found = []
        for cand in osrc.ESI_GEO_CANDIDATES:
            params = {"format": "JSON", "lang": "EN", **osrc.ESI_FILTERS, "geo": cand}
            try:
                resp = raw_store.http_get(url, params=params, session=session)
                cjs = resp.json()
                last = osrc.parse_jsonstat_single(cjs).index.max() if cjs.get("value") else None
            except (raw_store.DownloadError, ValueError) as exc:
                print(f"  ESI geo={cand}: {exc}")
                continue
            print(f"  ESI geo={cand}: last month {last}")
            if last is not None:
                found.append((last, -osrc.ESI_GEO_CANDIDATES.index(cand), cand, cjs, resp))
        if not found:
            print("ESI: no geo candidate returned data"); return 1
        _, _, geo, js, resp = max(found, key=lambda t: (t[0], t[1]))
        raw_store.save_bytes(resp.content, "esi", resp.url, raw_dir, "json", extra={"geo": geo})
    esi = osrc.build_esi(osrc.parse_jsonstat_single(js))
    esi.to_csv(OUT_DIR / "esi_monthly.csv", float_format="%.2f")
    print(f"ESI ({geo}): {esi.index.min()} to {esi.index.max()}  ({len(esi)} months)")
    return print_checks("ESI checks", osrc.esi_checks(esi))


def run_ameco(offline: bool, keep_zips: bool, session) -> int:
    raw_dir = RAW / "ameco"
    vintages = []
    for name, release, url in osrc.AMECO_VINTAGES:
        extracted = raw_dir / f"output_gap__{name}.csv"
        try:
            cached = pd.read_csv(extracted) if extracted.exists() else None
        except pd.errors.EmptyDataError:
            cached = None
        if cached is not None and len(cached):
            df, source = cached, "cached"  # only non-empty extractions count as done
        elif offline:
            print(f"  {name}: no extracted rows, skipped"); continue
        else:
            try:
                resp = raw_store.http_get(url, session=session)
            except raw_store.DownloadError as exc:
                print(f"  {name}: FAILED {exc}"); continue
            try:
                df = osrc.extract_output_gap(resp.content)
            except ValueError as exc:
                print(f"  {name}: cannot read ({exc})")
                df = pd.DataFrame(columns=["area", "CODE", "year", "value"])
            empty = len(df) == 0
            # keep the zip when nothing was found, so it can be inspected
            raw_store.save_bytes(resp.content, f"ameco_{name}", url, raw_dir, "zip",
                                 extra={"vintage": name, "rows_extracted": len(df)}, keep_file=keep_zips or empty)
            source = f"{len(resp.content) / 1e6:.0f} MB"
            if empty:
                if extracted.exists():
                    extracted.unlink()  # drop a stale empty cache
                print(f"  {name}  released {release}  {source:>7s}  NO OUTPUT GAP FOUND. Zip contents:")
                print(osrc.describe_zip(resp.content))
                continue
            df.to_csv(extracted, index=False)
        areas = ",".join(sorted(df["area"].unique())) if len(df) else "NONE"
        print(f"  {name}  released {release}  {source:>7s}  areas: {areas}")
        df["vintage"], df["release_date"] = name, pd.Timestamp(release)
        vintages.append(df)
    if not vintages:
        print("AMECO: nothing extracted"); return 1
    table = osrc.mark_current_area(pd.concat(vintages, ignore_index=True))
    table["available_from"] = table["release_date"] + pd.Timedelta(days=1)
    table.to_csv(OUT_DIR / "ameco_output_gap_vintages.csv", index=False, float_format="%.3f")
    return print_checks("AMECO checks", osrc.ameco_checks(table, [v[0] for v in osrc.AMECO_VINTAGES]))


def list_archive(session) -> int:
    """Print archive-page zip links that are not in our vintage table."""
    html = raw_store.http_get(osrc.AMECO_ARCHIVE_PAGE, session=session).text
    links = set(re.findall(r'href="([^"]*document/download/[^"]*\.zip[^"]*)"', html))
    ids = {re.search(r"download/([0-9a-f-]{36})", u).group(1) for u in links if re.search(r"download/([0-9a-f-]{36})", u)}
    ours = {re.search(r"download/([0-9a-f-]{36})", u).group(1) for _, _, u in osrc.AMECO_VINTAGES}
    new = ids - ours
    print(f"Archive page: {len(ids)} zip links; in our table: {len(ids & ours)}; not in our table: {len(new)}")
    for u in sorted(links):
        if any(i in u for i in new):
            print("  ", u)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=["fred", "esi", "ameco"], default=["fred", "esi", "ameco"])
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--keep-zips", action="store_true")
    ap.add_argument("--list-archive", action="store_true")
    args = ap.parse_args()
    session = requests.Session()
    if args.list_archive:
        return list_archive(session)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fails = 0
    for part in args.only:
        print(f"\n=== {part.upper()} ===")
        try:
            if part == "fred":
                fails += run_fred(args.offline, session)
            elif part == "esi":
                fails += run_esi(args.offline, session)
            else:
                fails += run_ameco(args.offline, args.keep_zips, session)
        except (raw_store.DownloadError, ValueError, KeyError) as exc:
            print(f"{part}: ERROR {exc}")
            fails += 1
    if fails:
        print(f"\n{fails} failure(s): inspect before using the data.")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
