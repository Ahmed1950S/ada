"""Chunk 2: public non-ECB sources.

  FRED      Brent oil, Fed funds target (point target to Dec 2008, range after),
            effective Fed funds rate. Daily, not revised.
  Eurostat  Economic Sentiment Indicator (ESI), euro area, monthly.
  AMECO     Output gap (AVGDGP) for the euro area from every archived
            Commission forecast vintage, Spring 2011 to today.

Real-time rules decided for this project (no historical release calendars
exist as data): RTD meeting-dated vintages wherever a series is in the RTD
(chunk 3); for everything here, a conservative publication-lag rule, stored
as an `available_from` column so later steps never have to guess:

  FRED daily      value for day d usable from d+1 (close of the day before a meeting)
  ESI month m     usable from the 1st calendar day of m+1
                  (actual release: about 2 working days before the end of m)
  AMECO vintage   usable from the day after its release date

Known limitations, to state in the data section:
  * ESI is the latest vintage. Seasonal-adjustment revisions are small but
    not zero, and there is no public ESI vintage archive.
  * AMECO vintages start in Spring 2011: no real-time AMECO output gap for
    1999-2010.
"""
from __future__ import annotations

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# FRED
# ---------------------------------------------------------------------------
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_SERIES = {
    "DCOILBRENTEU": "brent",          # Brent spot, USD/bbl (EIA)
    "DFF": "effr",                    # effective Fed funds rate
    "DFEDTAR": "fed_target",          # point target, ends 2008-12-15
    "DFEDTARU": "fed_target_upper",   # range, from 2008-12-16
    "DFEDTARL": "fed_target_lower",
}


def parse_fred_csv(text: str, expect: str | None = None) -> pd.DataFrame:
    """FRED fredgraph CSV -> date-indexed frame. Handles both header styles
    ('observation_date' since 2024, 'DATE' before) and '.' for missing.
    With `expect`, the file must hold exactly that one series."""
    try:
        df = pd.read_csv(io.StringIO(text), na_values=["."], dtype=str)
    except pd.errors.ParserError as exc:
        raise ValueError(f"not a plain CSV: {exc}") from exc
    date_col = next((c for c in df.columns if c.lower() in ("observation_date", "date")), None)
    if date_col is None:
        raise ValueError(f"No date column in FRED CSV; columns: {list(df.columns)}")
    df = df.set_index(pd.to_datetime(df.pop(date_col)))
    df.index.name = "date"
    if expect is not None and list(df.columns) != [expect]:
        raise ValueError(f"expected one column {expect}, got {list(df.columns)}")
    return df.apply(pd.to_numeric, errors="coerce")


def build_fred(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.rename(columns=FRED_SERIES)
    if {"fed_target_upper", "fed_target_lower"} <= set(df.columns):
        mid_range = (df["fed_target_upper"] + df["fed_target_lower"]) / 2
        df["fed_target_mid"] = df.get("fed_target").combine_first(mid_range) if "fed_target" in df else mid_range
    df = df.loc["1998-01-01":]
    df["available_from"] = df.index + pd.Timedelta(days=1)
    return df


FRED_EXPECTED = [
    ("2007-01-15", "fed_target_mid", 5.25, "eq"),
    ("2009-06-01", "fed_target_mid", 0.125, "eq"),
    ("2009-06-01", "fed_target_upper", 0.25, "eq"),
    ("2008-07-03", "brent", 140.0, "gt"),
]


def fred_checks(df: pd.DataFrame, today=None) -> list[tuple[str, str]]:
    out = []
    today = pd.Timestamp(today) if today is not None else pd.Timestamp.today().normalize()
    for col in ("brent", "fed_target_mid", "effr"):
        if col in df and df[col].notna().any():
            out.append(recency_check(df[col].dropna().index.max(), today, 14, col))
    for date, col, val, op in FRED_EXPECTED:
        ts = pd.Timestamp(date)
        if col not in df or ts not in df.index or pd.isna(df.at[ts, col]):
            out.append(("SKIP", f"{col} on {date}: missing"))
            continue
        got = df.at[ts, col]
        ok = abs(got - val) < 1e-9 if op == "eq" else got > val
        out.append(("PASS" if ok else "FAIL", f"{col} on {date} = {got:.3f} ({'=' if op == 'eq' else '>'} {val})"))
    if "fed_target_mid" in df:
        s = df.loc["1999-01-01":"2026-01-01", "fed_target_mid"]
        gaps = int(s.isna().sum())
        out.append(("PASS" if gaps == 0 else "FAIL", f"Fed target has no gaps 1999-2025, incl. the Dec 2008 switch ({gaps} missing days)"))
    return out


# ---------------------------------------------------------------------------
# ESI (Eurostat JSON-stat API, order-independent filters)
# ---------------------------------------------------------------------------
EUROSTAT_URL = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{dataset}"
ESI_DATASET = "ei_bssi_m_r2"
ESI_FILTERS = {"indic": "BS-ESI-I", "s_adj": "SA"}
# Bulgaria joined the euro area on 1 January 2026, so EA20 stops in Dec 2025.
# The script tries all and keeps the code with the most recent data.
ESI_GEO_CANDIDATES = ["EA21", "EA20", "EA19", "EA"]


def recency_check(last: pd.Timestamp, today: pd.Timestamp, max_days: int, what: str) -> tuple[str, str]:
    """Catch series that silently stopped (e.g. an old euro-area aggregate)."""
    age = (today - last).days
    ok = age <= max_days
    return ("PASS" if ok else "FAIL", f"{what} last observation {last.date()} is {age} days old (max {max_days})")


def parse_jsonstat_single(js: dict) -> pd.Series:
    """JSON-stat 2.0 with one series (all non-time dimensions of size 1)."""
    ids, sizes = js["id"], js["size"]
    time_dim = next((d for d in ids if d.lower() in ("time", "time_period")), None)
    if time_dim is None:
        raise ValueError(f"No time dimension in {ids}")
    other = int(np.prod([s for d, s in zip(ids, sizes) if d != time_dim]))
    if other != 1:
        raise ValueError(f"Expected one series, got {other} (dimension sizes {dict(zip(ids, sizes))})")
    index = js["dimension"][time_dim]["category"]["index"]
    if isinstance(index, list):
        index = {code: i for i, code in enumerate(index)}
    values = js["value"]
    if isinstance(values, list):
        values = {str(i): v for i, v in enumerate(values) if v is not None}
    pos_to_code = {pos: code for code, pos in index.items()}
    rows = {pos_to_code[int(k)]: v for k, v in values.items()}
    s = pd.Series(rows, dtype=float)
    s.index = pd.PeriodIndex([c.replace("M", "-") if "M" in c else c for c in s.index], freq="M")
    return s.sort_index()


def build_esi(s: pd.Series) -> pd.DataFrame:
    df = s.rename("esi").to_frame()
    df.index.name = "period"
    df["available_from"] = (df.index + 1).to_timestamp(how="start")  # 1st day of m+1
    return df


def esi_checks(df: pd.DataFrame, today=None) -> list[tuple[str, str]]:
    today = pd.Timestamp(today) if today is not None else pd.Timestamp.today().normalize()
    # month m is released at the end of m: allow about two months
    out = [recency_check(df.index.max().to_timestamp(how="start"), today, 70, "ESI")]
    p = pd.Period("2020-04", "M")
    if p in df.index:
        v = df.at[p, "esi"]
        out.append(("PASS" if v < 75 else "FAIL", f"ESI April 2020 = {v:.1f} (COVID trough, expected < 75)"))
    m = df.loc["2005-01":"2019-12", "esi"].mean()
    out.append(("PASS" if 95 <= m <= 105 else "FAIL", f"ESI mean 2005-2019 = {m:.1f} (scaled to about 100)"))
    return out


# ---------------------------------------------------------------------------
# AMECO vintages
# ---------------------------------------------------------------------------
_DL = "https://economy-finance.ec.europa.eu/document/download/"
# (vintage, release date, url). Dates from the AMECO archive page, 4 Nov 2026.
# Exception: the archive lists Autumn 2025 as "3 June 2025", which cannot be
# right for an autumn forecast; the AMECO page refers to a release of
# 17/11/2025, used here. Spring 2026 is the current release (3 June 2026).
AMECO_VINTAGES = [
    ("2011-spring", "2011-05-05", _DL + "e8b9a0ee-8f28-4c86-999d-c8dd1a166e60_en?filename=ameco_spring2011.zip"),
    ("2011-autumn", "2011-11-10", _DL + "af1d61bb-6a83-4bc2-ad9a-b00b4f551b8e_en?filename=ameco_autumn2011.zip"),
    ("2012-spring", "2012-05-08", _DL + "6b88702e-dbea-41da-af92-3beda9cc5e43_en?filename=ameco_spring2012.zip"),
    ("2012-autumn", "2012-11-08", _DL + "6a98c5a3-5b99-4fd2-ac1b-d7255293a38a_en?filename=ameco_autumn2012.zip"),
    ("2013-winter", "2013-03-07", _DL + "d2dc1994-e9e0-4751-a108-a319a9ac5bc8_en?filename=winter_2013.zip"),
    ("2013-spring", "2013-05-08", _DL + "af0377ee-ab3e-4fdf-b147-b81183728402_en?filename=ameco_spring2013.zip"),
    ("2013-autumn", "2013-11-07", _DL + "3b4daf03-9de1-41e6-b260-89a10de26f0a_en?filename=ameco_autumn2013.zip"),
    ("2014-winter", "2014-02-25", _DL + "c34a39a8-1932-4ad8-b18a-5af2b2036737_en?filename=winter_2014.zip"),
    ("2014-spring", "2014-05-08", _DL + "e5dfa67a-695a-4535-9615-e594cf88fd85_en?filename=ameco_spring2014.zip"),
    ("2014-autumn", "2014-11-06", _DL + "e18a0d7f-bb2f-41fa-92ad-34b6d55dd80a_en?filename=ameco_autumn2014.zip"),
    ("2015-winter", "2015-02-04", _DL + "87ee798c-a6d4-4653-8539-9c948dca7743_en?filename=winter_2015.zip"),
    ("2015-spring", "2015-05-07", _DL + "af291ff7-1b5d-4343-805f-061c8362ae60_en?filename=ameco_spring2015.zip"),
    ("2015-autumn", "2015-11-05", _DL + "8ff15496-dc11-45e8-8711-820eae40f27e_en?filename=ameco_autumn2015.zip"),
    ("2016-winter", "2016-02-04", _DL + "f7cccbf2-db5e-4ca5-a3c9-9f461c6546c4_en?filename=winter_2016.zip"),
    ("2016-spring", "2016-05-03", _DL + "ac6e8f81-3ae8-4cdf-9776-e1fd34449cb3_en?filename=ameco_spring2016.zip"),
    ("2016-autumn", "2016-11-09", _DL + "2bad1334-5866-404f-9f60-ffe2f8ee951c_en?filename=ameco_autumn20161.zip"),
    ("2017-winter", "2017-02-13", _DL + "bda76528-cc84-4efa-98a4-39f8c9763a2d_en?filename=winter_2017.zip"),
    ("2017-spring", "2017-05-11", _DL + "ada26fc5-3ce0-412c-af3c-6937376ae6af_en?filename=ameco_spring20171.zip"),
    ("2017-autumn", "2017-11-09", _DL + "b7b692aa-44e3-4a75-9501-7379dfaafa50_en?filename=ameco_autumn20171.zip"),
    ("2018-spring", "2018-05-03", _DL + "66a10fb5-0c73-4fcf-831a-e58d25ca79bf_en?filename=ameco_spring20181.zip"),
    ("2018-autumn", "2018-11-08", _DL + "5cfc8121-138b-4c42-9411-90df559b21db_en?filename=ameco_autumn20181.zip"),
    ("2019-spring", "2019-05-07", _DL + "2dbfb168-f2f9-43b8-bfb7-c6efa0e4da88_en?filename=ameco_spring2019.zip"),
    ("2019-autumn", "2019-11-07", _DL + "d7f7871e-fa02-46f2-b9b8-4fed822bd72d_en?filename=ameco_autumn2019.zip"),
    ("2020-spring", "2020-05-06", _DL + "e6e8f547-0d9b-40f6-b9d8-98d11b502696_en?filename=ameco_spring2020.zip"),
    ("2020-autumn", "2020-11-05", _DL + "e058b7c7-a9c6-4340-abe1-a6669c469592_en?filename=ameco_autumn2020.zip"),
    ("2021-spring", "2021-05-12", _DL + "17372dca-211c-42b6-9a1d-89559b985d23_en?filename=ameco_spring2021.zip"),
    ("2021-autumn", "2021-11-11", _DL + "a522fc1a-c386-4c3e-80dd-50de123fb773_en?filename=ameco_autumn2021.zip"),
    ("2022-spring", "2022-05-16", _DL + "c5be576e-fbea-45f3-98a5-3cf59d16d70a_en?filename=ameco_spring2022.zip"),
    ("2022-autumn", "2022-11-17", _DL + "b16e473a-04ef-4ec8-b2f8-1e0c30a39d3c_en?filename=ameco_autumn2022.zip"),
    ("2023-spring", "2023-05-15", _DL + "adbcba6f-8169-4d6d-80e7-7a365ff6e87d_en?filename=ameco_spring2023.zip"),
    ("2023-autumn", "2023-11-27", _DL + "6a48b097-bd09-496b-908f-404d0e85cff8_en?filename=AMECO_2023_Autumn_Revised.zip"),
    ("2024-spring", "2024-05-15", _DL + "ad8d7bd0-c4d9-4860-b597-bb613408d6bd_en?filename=AMECO_2024_Spring_final.zip"),
    ("2024-autumn", "2024-11-15", _DL + "9c2630c3-6c25-456d-b484-6b05c202e8ce_en?filename=ameco0.zip"),
    ("2025-spring", "2025-05-19", _DL + "b4b375e7-80a6-4581-b8fd-9c207790cd01_en?filename=ameco0.zip"),
    ("2025-autumn", "2025-11-17", _DL + "92bd1d5e-35e8-4a94-a8b1-8d919ced4cdb_en?filename=ameco-autumn2025.zip"),
    ("2026-spring", "2026-06-03", _DL + "03324a2c-995c-4163-a57d-62eb2d7e80df_en"),
]
AMECO_ARCHIVE_PAGE = (
    "https://economy-finance.ec.europa.eu/economic-research-and-databases/"
    "economic-databases/ameco-database/ameco-archive_en"
)
AMECO_VAR = "AVGDGP"  # gap between actual and potential GDP, % of potential


TEXT_EXT = (".txt", ".csv")
EXCEL_EXT = (".xlsx", ".xls")


def _decode(raw: bytes) -> str:
    """UTF-16 (with BOM), UTF-8 (with or without BOM), else latin-1."""
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _norm_cols(cols) -> list[str]:
    return [str(c).replace("﻿", "").strip().upper() for c in cols]


def _read_table(raw: bytes) -> pd.DataFrame | None:
    """Read one AMECO text member (semicolon or comma separated)."""
    text = _decode(raw)
    first = text.split("\n", 1)[0]
    sep = ";" if first.count(";") >= first.count(",") else ","
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str)
    except pd.errors.ParserError:
        return None
    df.columns = _norm_cols(df.columns)
    return df if "CODE" in df.columns else None


def _read_excel(raw: bytes, name: str) -> list[pd.DataFrame]:
    """All sheets of a workbook whose header row (within the first 15 rows) has CODE."""
    out = []
    sheets = pd.read_excel(io.BytesIO(raw), sheet_name=None, header=None, dtype=str)
    for sheet in sheets.values():
        for i in range(min(15, len(sheet))):
            row = _norm_cols(sheet.iloc[i].tolist())
            if "CODE" in row:
                df = sheet.iloc[i + 1:].copy()
                df.columns = row
                out.append(df)
                break
    return out


def _members(zip_bytes: bytes, prefix: str = "", depth: int = 0):
    """Yield (name, bytes) for every file, descending into nested zips."""
    zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    for n in zf.namelist():
        if n.endswith("/"):
            continue
        data = zf.read(n)
        if n.lower().endswith(".zip") and depth < 2:
            yield from _members(data, prefix + n + "/", depth + 1)
        else:
            yield prefix + n, data


def describe_zip(zip_bytes: bytes, max_members: int = 25) -> str:
    """What is inside a vintage zip: names, sizes, first line of text files."""
    lines = []
    for i, (name, data) in enumerate(_members(zip_bytes)):
        if i >= max_members:
            lines.append("  ...")
            break
        first = ""
        if name.lower().endswith(TEXT_EXT):
            first = _decode(data[:400]).split("\n", 1)[0][:120]
        lines.append(f"  {name}  ({len(data) / 1e6:.1f} MB)  {first!r}" if first else f"  {name}  ({len(data) / 1e6:.1f} MB)")
    return "\n".join(lines)


def _filter_gap(df: pd.DataFrame) -> pd.DataFrame:
    code = df["CODE"].astype(str).str.strip()
    parts = code.str.split(".")
    mask = (parts.str[-1] == AMECO_VAR) & parts.str[0].str.startswith("EA")
    sub = df[mask].copy()
    if sub.empty:
        return sub
    years = [c for c in sub.columns if re.fullmatch(r"\d{4}", c)]
    sub["CODE"] = code[mask]
    long = sub.melt(id_vars=["CODE"], value_vars=years, var_name="year", value_name="value")
    long["value"] = pd.to_numeric(long["value"].str.strip() if long["value"].dtype == object else long["value"], errors="coerce")
    long["area"] = long["CODE"].str.split(".").str[0]
    long["year"] = long["year"].astype(int)
    return long.dropna(subset=["value"])[["area", "CODE", "year", "value"]]


def extract_output_gap(zip_bytes: bytes) -> pd.DataFrame:
    """Output-gap rows for all euro-area aggregates (EA12 ... EA21) in one vintage zip.

    Text files first; workbooks are tried whenever text files gave no rows
    (a zip may hold a readme .txt next to the data workbook). Nested zips
    are opened too.
    """
    members = list(_members(zip_bytes))
    frames = []
    for name, data in members:
        if name.lower().endswith(TEXT_EXT):
            df = _read_table(data)
            if df is not None:
                frames.append(_filter_gap(df))
    if not any(len(f) for f in frames):
        for name, data in members:
            if name.lower().endswith(EXCEL_EXT):
                try:
                    frames.extend(_filter_gap(df) for df in _read_excel(data, name))
                except ImportError as exc:  # .xls needs the xlrd package
                    raise ValueError(f"{name}: {exc}") from exc
    frames = [f for f in frames if len(f)]
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["area", "CODE", "year", "value"])
    return out.drop_duplicates(subset=["CODE", "year"])


def mark_current_area(table: pd.DataFrame) -> pd.DataFrame:
    """Flag, per vintage, the euro-area aggregate with the most members
    (EA21 > EA20 > ...): the euro area as defined in that forecast."""
    t = table.copy()
    t["n_members"] = t["area"].str.extract(r"EA(\d+)", expand=False).astype(float)
    top = t.groupby("vintage")["n_members"].transform("max")
    t["is_current_area"] = t["n_members"] == top
    return t.drop(columns="n_members")


def ameco_asof(vintages: pd.DataFrame, date) -> pd.DataFrame:
    """Rows of the latest vintage usable on `date` (available_from <= date)."""
    date = pd.Timestamp(date)
    usable = vintages[vintages["available_from"] <= date]
    if usable.empty:
        return usable
    last = usable["release_date"].max()
    return usable[usable["release_date"] == last]


def ameco_checks(table: pd.DataFrame, expected_vintages: list[str]) -> list[tuple[str, str]]:
    out = []
    got = set(table["vintage"].unique())
    missing = [v for v in expected_vintages if v not in got]
    out.append(("PASS" if not missing else "FAIL", f"output gap found in {len(got)} of {len(expected_vintages)} vintages; missing: {missing}"))
    g09 = table[table["year"] == 2009].groupby("vintage")["value"].min()
    bad = g09[g09 > -1].index.tolist()
    out.append(("PASS" if not bad and len(g09) else "FAIL", f"2009 euro-area output gap below -1% in every vintage (violations: {bad})"))
    return out
