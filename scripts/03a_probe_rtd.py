"""Chunk 3, step A: probe the ECB Real-Time Database (RTD) before building it.

Writes data/raw/rtd/probe_report.txt describing:
  1. the series catalogue (all RTD series, last observation, title), with the
     series relevant to this project highlighted
  2. the exact layout of an includeHistory=true response (columns, first rows),
     for one HICP series, in csvdata format
  3. what is inside the four pre-2015 vintage zip files

Usage (from the project root):
    python scripts/03a_probe_rtd.py
Then send me data/raw/rtd/probe_report.txt (attach the file or paste it).
All downloads are kept in data/raw/rtd/ with a manifest, so step B can reuse them.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import ecb_api, raw_store  # noqa: E402
from src.other_sources import describe_zip  # noqa: E402

RAW = ROOT / "data" / "raw" / "rtd"
REPORT = RAW / "probe_report.txt"
ZIP_URL = "https://data.ecb.europa.eu/sites/default/files/2024-08/{name}.zip"
ZIP_NAMES = ["monthly", "quarterly", "annual", "rtdb38"]
KEYWORDS = ["HICP", "unemploy", "gross domestic", "GDP", "wage", "compensation",
            "M3", "sentiment", "oil", "exchange", "Euribor", "Eonia"]

lines: list[str] = []


def out(text: str = "") -> None:
    print(text)
    lines.append(text)


def catalogue(session) -> pd.DataFrame | None:
    out("=" * 78 + "\n1. SERIES CATALOGUE (one request, last observation of every series)\n" + "=" * 78)
    try:
        text, url = ecb_api.fetch_csv("RTD", "", start=None, session=session,
                                      extra_params={"lastNObservations": "1"})
    except ecb_api.ECBRequestError as exc:
        out(f"FAILED: {exc}")
        return None
    raw_store.save_bytes(text.encode("utf-8"), "rtd_catalogue", url, RAW, "csv")
    df = pd.read_csv(io.StringIO(text), dtype=str)
    out(f"columns: {list(df.columns)}")
    out(f"series: {df['KEY'].nunique()}")
    cols = [c for c in ("KEY", "TIME_PERIOD", "TITLE") if c in df.columns]
    hits = df[df["TITLE"].str.contains("|".join(KEYWORDS), case=False, na=False)] if "TITLE" in df else df
    out(f"\nSeries matching {KEYWORDS} ({len(hits)}):")
    with pd.option_context("display.max_colwidth", 110, "display.width", 250):
        out(hits[cols].sort_values("KEY").to_string(index=False))
    return df


def history(df: pd.DataFrame | None, session) -> None:
    out("\n" + "=" * 78 + "\n2. includeHistory=true LAYOUT (one HICP series)\n" + "=" * 78)
    key = None
    if df is not None and "TITLE" in df:
        hicp = df[df["TITLE"].str.contains("HICP", case=False, na=False) & df["KEY"].str.startswith("RTD.M")]
        if len(hicp):
            key = hicp["KEY"].iloc[0]
    if key is None:
        out("No monthly HICP series found in the catalogue; skipped.")
        return
    short = key.split(".", 1)[1]
    out(f"series: {key}")
    try:
        text, url = ecb_api.fetch_csv("RTD", short, start=None, session=session,
                                      extra_params={"includeHistory": "true"})
    except ecb_api.ECBRequestError as exc:
        out(f"FAILED: {exc}")
        return
    raw_store.save_bytes(text.encode("utf-8"), "rtd_history_probe", url, RAW, "csv")
    h = pd.read_csv(io.StringIO(text), dtype=str)
    out(f"rows: {len(h)}   bytes: {len(text)}")
    out(f"columns: {list(h.columns)}")
    for c in h.columns:
        n = h[c].nunique(dropna=True)
        sample = h[c].dropna().unique()[:4].tolist()
        out(f"  {c:28s} {n:6d} distinct   e.g. {sample}")
    out("\nfirst 12 rows:")
    with pd.option_context("display.max_columns", 50, "display.width", 250, "display.max_colwidth", 40):
        out(h.head(12).to_string(index=False))
        tp = "TIME_PERIOD" if "TIME_PERIOD" in h else None
        if tp:
            p = h[tp].dropna().iloc[len(h) // 2]
            out(f"\nall rows for one period ({p}), i.e. its revision history:")
            out(h[h[tp] == p].to_string(index=False))


def zips(session) -> None:
    out("\n" + "=" * 78 + "\n3. PRE-2015 VINTAGE FILES\n" + "=" * 78)
    for name in ZIP_NAMES:
        url = ZIP_URL.format(name=name)
        try:
            resp = raw_store.http_get(url, session=session)
        except raw_store.DownloadError as exc:
            out(f"{name}.zip: FAILED {exc}")
            continue
        raw_store.save_bytes(resp.content, f"rtd_{name}", url, RAW, "zip")
        out(f"\n{name}.zip ({len(resp.content) / 1e6:.1f} MB):")
        try:
            out(describe_zip(resp.content, max_members=12))
        except Exception as exc:  # noqa: BLE001 - report anything unexpected
            out(f"  cannot open: {exc}")
        peek_first_workbook(resp.content)


def peek_first_workbook(zip_bytes: bytes) -> None:
    """Show the top-left corner of the first spreadsheet that mentions HICP (or the first one)."""
    import zipfile
    zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    names = [n for n in zf.namelist() if n.lower().endswith((".xls", ".xlsx", ".csv"))]
    if not names:
        return
    pick = next((n for n in names if "hicp" in n.lower()), names[0])
    try:
        if pick.lower().endswith(".csv"):
            df = pd.read_csv(io.BytesIO(zf.read(pick)), header=None, nrows=12, dtype=str)
            out(f"  top-left of {pick}:")
            out(df.iloc[:, :8].to_string())
            return
        sheets = pd.read_excel(io.BytesIO(zf.read(pick)), sheet_name=None, header=None, nrows=12)
    except ImportError as exc:
        out(f"  {pick}: needs a package to read ({exc}); run: pip install xlrd")
        return
    except Exception as exc:  # noqa: BLE001
        out(f"  {pick}: cannot read ({exc})")
        return
    out(f"  {pick}: sheets {list(sheets)[:6]}")
    first_name, first = next(iter(sheets.items()))
    out(f"  top-left of sheet '{first_name}':")
    with pd.option_context("display.width", 250, "display.max_colwidth", 25):
        out(first.iloc[:12, :8].to_string())


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    df = catalogue(session)
    history(df, session)
    zips(session)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport written to {REPORT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
