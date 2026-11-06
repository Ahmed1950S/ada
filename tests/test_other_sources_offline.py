"""Offline tests for chunk 2 (FRED, ESI, AMECO). No network."""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import other_sources as osrc  # noqa: E402


# --------------------------------------------------------------------- FRED
def fred_text(header="observation_date"):
    dates = pd.date_range("2007-01-12", "2009-06-02", freq="D")
    rows = [f"{header},DCOILBRENTEU,DFF,DFEDTAR,DFEDTARU,DFEDTARL"]
    for d in dates:
        old = d <= pd.Timestamp("2008-12-15")
        brent = "." if d.weekday() >= 5 else ("143.95" if d == pd.Timestamp("2008-07-03") else "90.0")
        tar = "5.25" if d < pd.Timestamp("2007-09-18") else ("2.0" if old else "")
        up, lo = ("", "") if old else ("0.25", "0.00")
        rows.append(f"{d.date()},{brent},1.0,{tar},{up},{lo}")
    return "\n".join(rows) + "\n"


@pytest.mark.parametrize("header", ["observation_date", "DATE"])
def test_fred_parse_and_target_splice(header):
    df = osrc.build_fred(osrc.parse_fred_csv(fred_text(header)))
    assert pd.isna(df.at[pd.Timestamp("2007-01-13"), "brent"])  # weekend '.'
    assert df.at[pd.Timestamp("2007-01-15"), "fed_target_mid"] == 5.25
    assert df.at[pd.Timestamp("2009-06-01"), "fed_target_mid"] == 0.125
    assert df["fed_target_mid"].notna().all()  # no gap at the Dec 2008 switch
    assert df.at[pd.Timestamp("2009-06-01"), "available_from"] == pd.Timestamp("2009-06-02")
    results = osrc.fred_checks(df, today="2009-06-05")
    assert [s for s, _ in results if s == "FAIL"] == []
    # a stale download is caught
    assert any(s == "FAIL" for s, _ in osrc.fred_checks(df, today="2026-11-04"))


# ---------------------------------------------------------------------- ESI
def jsonstat(codes, values, as_list=False):
    idx = {c: i for i, c in enumerate(codes)}
    val = list(values) if as_list else {str(i): v for i, v in enumerate(values) if v is not None}
    return {
        "version": "2.0", "class": "dataset",
        "id": ["freq", "indic", "s_adj", "geo", "time"], "size": [1, 1, 1, 1, len(codes)],
        "dimension": {"time": {"category": {"index": idx}}},
        "value": val,
    }


@pytest.mark.parametrize("fmt", ["%Y-%m", "%YM%m"])
@pytest.mark.parametrize("as_list", [False, True])
def test_esi_jsonstat_and_lag_rule(fmt, as_list):
    periods = pd.period_range("2005-01", "2020-06", freq="M")
    codes = [p.strftime(fmt) for p in periods]
    vals = [65.0 if str(p) == "2020-04" else 100.0 for p in periods]
    vals[3] = None  # a missing value
    s = osrc.parse_jsonstat_single(jsonstat(codes, vals, as_list))
    esi = osrc.build_esi(s)
    assert esi.at[pd.Period("2020-04", "M"), "available_from"] == pd.Timestamp("2020-05-01")
    assert pd.Period("2005-04", "M") not in esi.index
    assert all(st == "PASS" for st, _ in osrc.esi_checks(esi, today="2020-08-01"))


def test_esi_recency_catches_old_aggregate():
    periods = pd.period_range("2005-01", "2025-12", freq="M")
    esi = osrc.build_esi(pd.Series(100.0, index=periods))
    status, msg = osrc.esi_checks(esi, today="2026-11-04")[0]
    assert status == "FAIL" and "2025-12-01" in msg
    periods = pd.period_range("2005-01", "2026-10", freq="M")
    esi = osrc.build_esi(pd.Series(100.0, index=periods))
    assert osrc.esi_checks(esi, today="2026-11-04")[0][0] == "PASS"


def test_fred_single_series_expectation():
    text = "observation_date,DFF\n2020-01-02,1.55\n2020-01-03,.\n"
    df = osrc.parse_fred_csv(text, expect="DFF")
    assert list(df.columns) == ["DFF"] and pd.isna(df["DFF"].iloc[1])
    with pytest.raises(ValueError, match="expected one column"):
        osrc.parse_fred_csv(text, expect="DCOILBRENTEU")
    with pytest.raises(ValueError, match="not a plain CSV"):
        osrc.parse_fred_csv("a,b\n1,2\n3,4,5\n")


def test_jsonstat_rejects_multiple_series():
    js = jsonstat(["2020-01"], [1.0])
    js["size"] = [1, 2, 1, 1, 1]
    with pytest.raises(ValueError, match="one series"):
        osrc.parse_jsonstat_single(js)


# -------------------------------------------------------------------- AMECO
def ameco_txt(area="EA19", gap09="-4.1", encoding="latin-1"):
    lines = [
        "CODE;COUNTRY;SUB-CHAPTER;TITLE;UNIT;2008;2009;2010;",
        f"{area}.1.0.0.0.AVGDGP;Euro area;06 Output gap;Gap between actual and potential GDP;% of potential;2.1;{gap09};-2.0;",
        "DE.1.0.0.0.AVGDGP;Germany;06;Gap;%;1.5;-5.0;-1.0;",
        f"{area}.1.0.0.0.NUTN;Zone euro (é);01;Unemployment;%;7.5;9.5;10.0;",
        f"{area}.1.0.0.0.AVGDGP2;Other;06;Not the gap;%;1;1;1;",
    ]
    return ("\n".join(lines) + "\n").encode(encoding)


def make_zip(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, content in members.items():
            zf.writestr(name, content)
    return buf.getvalue()


def test_ameco_txt_extraction():
    z = make_zip({"AMECO1.TXT": b"CODE;TITLE;2009;\nEA19.1.0.0.0.NETD;x;1;\n", "AMECO6.TXT": ameco_txt()})
    df = osrc.extract_output_gap(z)
    assert set(df["CODE"]) == {"EA19.1.0.0.0.AVGDGP"}  # excludes DE, NUTN, AVGDGP2
    assert df.set_index("year").at[2009, "value"] == pytest.approx(-4.1)
    assert sorted(df["year"]) == [2008, 2009, 2010]


def test_ameco_xlsx_only_archive():
    pytest.importorskip("openpyxl")
    frame = pd.DataFrame({"CODE": ["EA20.1.0.0.0.AVGDGP", "FR.1.0.0.0.AVGDGP"], "TITLE": ["g", "g"],
                          "2009": ["-3.9", "-3.0"], "2010": ["-1.8", "-1.0"]})
    buf = io.BytesIO()
    frame.to_excel(buf, index=False)
    df = osrc.extract_output_gap(make_zip({"ameco.xlsx": buf.getvalue()}))
    assert set(df["area"]) == {"EA20"} and len(df) == 2


def test_ameco_asof_and_checks():
    rows = []
    for name, rel, gap in [("2011-spring", "2011-05-05", -3.5), ("2011-autumn", "2011-11-10", -3.2)]:
        for y, v in [(2009, gap), (2010, -1.0)]:
            rows.append({"area": "EA17", "CODE": "EA17.1.0.0.0.AVGDGP", "year": y, "value": v,
                         "vintage": name, "release_date": pd.Timestamp(rel)})
    t = pd.DataFrame(rows)
    t["available_from"] = t["release_date"] + pd.Timedelta(days=1)
    assert ameco_vintage(t, "2011-11-10") == "2011-spring"  # release day itself: not yet usable
    assert ameco_vintage(t, "2011-11-11") == "2011-autumn"
    assert osrc.ameco_asof(t, "2011-01-01").empty
    res = osrc.ameco_checks(t, ["2011-spring", "2011-autumn", "2012-spring"])
    assert res[0][0] == "FAIL" and "2012-spring" in res[0][1]
    assert res[1][0] == "PASS"


def ameco_vintage(t, date):
    return osrc.ameco_asof(t, date)["vintage"].iloc[0]


def test_vintage_table_sane():
    names = [v[0] for v in osrc.AMECO_VINTAGES]
    dates = [pd.Timestamp(v[1]) for v in osrc.AMECO_VINTAGES]
    assert len(names) == len(set(names))
    assert dates == sorted(dates)  # chronological, so no mislabelled date slipped in
    for name, d in zip(names, dates):
        season = name.split("-")[1]
        assert {"winter": (1, 3), "spring": (4, 6), "autumn": (10, 12)}[season][0] <= d.month <= \
               {"winter": (1, 3), "spring": (4, 6), "autumn": (10, 12)}[season][1], name


# ------------------------------------------------- AMECO packaging variants
def test_ameco_nested_zip():
    inner = make_zip({"AMECO6.TXT": ameco_txt()})
    df = osrc.extract_output_gap(make_zip({"ameco_autumn2020.zip": inner, "readme.pdf": b"%PDF"}))
    assert set(df["area"]) == {"EA19"} and len(df) == 3


def test_ameco_readme_txt_next_to_workbook():
    pytest.importorskip("openpyxl")
    sheet = pd.DataFrame([["AMECO autumn 2021", None, None], [None, None, None],
                          ["CODE", "TITLE", "2009"], ["EA19.1.0.0.0.AVGDGP", "gap", "-4.0"]])
    buf = io.BytesIO()
    sheet.to_excel(buf, index=False, header=False)
    z = make_zip({"readme.txt": b"This archive contains AMECO data.\n", "AMECO.xlsx": buf.getvalue()})
    df = osrc.extract_output_gap(z)
    assert df.set_index("year").at[2009, "value"] == pytest.approx(-4.0)


def test_ameco_utf16_text():
    raw = ameco_txt(encoding="utf-8").decode("utf-8").encode("utf-16")
    df = osrc.extract_output_gap(make_zip({"AMECO6.TXT": raw}))
    assert len(df) == 3


def test_describe_zip_lists_nested_members():
    inner = make_zip({"AMECO6.TXT": ameco_txt()})
    text = osrc.describe_zip(make_zip({"x.zip": inner}))
    assert "x.zip/AMECO6.TXT" in text and "CODE;COUNTRY" in text


def test_mark_current_area():
    t = pd.DataFrame({"vintage": ["v1"] * 3 + ["v2"] * 2,
                      "area": ["EA12", "EA16", "EA17", "EA12", "EA21"]})
    m = osrc.mark_current_area(t)
    assert m.loc[m["is_current_area"], "area"].tolist() == ["EA17", "EA21"]
