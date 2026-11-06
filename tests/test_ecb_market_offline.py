"""Offline tests for chunk 1: no network, mock ECB csvdata responses.

Run from the project root:  python -m pytest tests -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import ecb_api, ecb_market, svensson  # noqa: E402


def csvdata(rows: list[tuple[str, str, float]]) -> str:
    """Mimic the ECB csvdata layout (extra columns included on purpose)."""
    lines = ["KEY,FREQ,REF_AREA,TIME_PERIOD,OBS_VALUE,OBS_STATUS,TITLE"]
    for key, period, value in rows:
        lines.append(f"{key},D,U2,{period},{value},A,some title")
    return "\n".join(lines) + "\n"


def fm(item: str) -> str:
    return f"FM.D.U2.EUR.4F.KR.{item}.LEV"


# A small, realistic slice of history (effective dates), only change dates.
KEY_RATE_ROWS = [
    (fm("DFR"), "1999-01-01", 2.00), (fm("DFR"), "2003-06-09", 1.00),
    (fm("DFR"), "2008-10-09", 3.25), (fm("DFR"), "2008-12-10", 2.00),
    (fm("MRR_FR"), "1999-01-01", 3.00), (fm("MRR_FR"), "2000-06-15", 4.25),
    (fm("MRR_MBR"), "2000-06-28", 4.25), (fm("MRR_MBR"), "2003-06-09", 2.00),
    (fm("MRR_FR"), "2008-10-15", 3.75), (fm("MRR_FR"), "2008-12-10", 2.50),
    (fm("MRR_RT"), "1999-01-01", 3.00), (fm("MRR_RT"), "2000-06-15", 4.25),
    (fm("MRR_RT"), "2003-06-09", 2.00), (fm("MRR_RT"), "2008-10-15", 3.75),
    (fm("MRR_RT"), "2008-12-10", 2.50),
    (fm("MLFR"), "1999-01-01", 4.50), (fm("MLFR"), "2003-06-09", 3.00),
    (fm("MLFR"), "2008-10-15", 4.25), (fm("MLFR"), "2008-12-10", 3.00),
]


def test_parse_csvdata_and_bad_layout():
    df = ecb_api.parse_csvdata(csvdata(KEY_RATE_ROWS))
    assert set(df.columns) >= {"KEY", "TIME_PERIOD", "OBS_VALUE"}
    assert df["OBS_VALUE"].dtype.kind == "f"
    with pytest.raises(ecb_api.ECBRequestError):
        ecb_api.parse_csvdata("foo,bar\n1,2\n")


def test_key_rates_step_function_and_mro_regimes():
    long = ecb_api.parse_csvdata(csvdata(KEY_RATE_ROWS))
    daily, changes, check = ecb_market.build_key_rates(long, end="2009-01-31")
    # every calendar day, no gaps
    assert daily.index.is_monotonic_increasing
    assert (daily.index.to_series().diff().dropna() == pd.Timedelta("1D")).all()
    assert daily.notna().all().all()
    # values inside each regime
    assert daily.at[pd.Timestamp("2004-01-15"), "MRO"] == 2.00  # variable-rate era
    assert daily.at[pd.Timestamp("2008-11-01"), "MRO"] == 3.75  # fixed rate again
    assert daily.at[pd.Timestamp("2008-11-01"), "DFR"] == 3.25
    # the day before an effective date still has the old rate
    assert daily.at[pd.Timestamp("2008-10-08"), "DFR"] == 1.00
    # the MRR_RT series and our own merge agree
    assert check["days_differing_from_own_merge"] == 0
    # change log holds effective dates only, with deltas
    assert pd.Timestamp("2008-10-09") in changes.index
    assert changes.loc[pd.Timestamp("2008-12-10"), "dDFR"] == pytest.approx(-1.25)


def test_merge_detects_regime_mismatch():
    rows = [r for r in KEY_RATE_ROWS if not (r[0] == fm("MRR_RT") and r[1] == "2003-06-09")]
    long = ecb_api.parse_csvdata(csvdata(rows))
    _, _, check = ecb_market.build_key_rates(long, end="2009-01-31")
    assert check["days_differing_from_own_merge"] > 0


def test_svensson_limits_and_consistency():
    p = dict(b0=3.0, b1=-1.0, b2=2.0, b3=-1.5, t1=1.5, t2=8.0)
    args = list(p.values())
    # limit at m -> 0: spot = instantaneous forward = b0 + b1
    assert svensson.spot(1e-10, *args) == pytest.approx(2.0, abs=1e-8)
    assert svensson.inst_forward(0.0, *args) == pytest.approx(2.0)
    # forward over [m1, m2] equals the average instantaneous forward on it
    m1, m2 = 0.5, 1.5
    grid = np.linspace(m1, m2, 20001)
    avg = np.trapezoid(svensson.inst_forward(grid, *args), grid) / (m2 - m1)
    assert svensson.forward(m1, m2, *args) == pytest.approx(avg, abs=1e-8)


def test_market_merge_svensson_refit_and_eonia_spread():
    dates = pd.bdate_range("2019-10-01", "2019-10-10")
    p = dict(BETA0=0.5, BETA1=-1.0, BETA2=1.0, BETA3=-2.0, TAU1=1.2, TAU2=9.0)
    yc_rows = []
    for d in dates:
        ds = d.date().isoformat()
        for k, v in p.items():
            yc_rows.append((f"YC.B.U2.EUR.4F.G_N_A.SV_C_YM.{k}", ds, v))
        for item, m in [("SR_1Y", 1.0), ("SR_10Y", 10.0)]:
            val = round(float(svensson.spot(m, *p.values())), 6)  # published rounding
            yc_rows.append((f"YC.B.U2.EUR.4F.G_N_A.SV_C_YM.{item}", ds, val))
    est = [("EST.B.EU000A2X2A25.WT", d.date().isoformat(), -0.55) for d in dates[1:]]
    eon = [("FM.D.U2.EUR.4F.MM.EONIA.HSTA", d.date().isoformat(), -0.465) for d in dates[1:]]
    frames = {
        "yield_curve": ecb_api.parse_csvdata(csvdata(yc_rows)),
        "estr": ecb_api.parse_csvdata(csvdata(est)),
        "eonia": ecb_api.parse_csvdata(csvdata(eon)),
    }
    market = ecb_market.build_market(frames)
    assert {"yc_aaa_beta0", "yc_aaa_tau2", "yc_aaa_sr_10y", "estr", "eonia"} <= set(market.columns)
    res = ecb_market.svensson_check(market, "aaa")
    assert max(res["max_abs_error_pp"].values()) < 1e-5
    assert res["days_above_0.001pp"] == []
    # a corrupted day is listed
    bad = market.copy()
    bad.loc[bad.index[3], "yc_aaa_sr_10y"] += 0.01
    assert ecb_market.svensson_check(bad, "aaa")["days_above_0.001pp"] == [bad.index[3].date().isoformat()]
    # EONIA = EUR STR + 8.5bp check passes; daily DFR table missing -> rate checks skip
    daily = pd.DataFrame({"DFR": [-0.5]}, index=pd.DatetimeIndex(["2019-10-15"]))
    results = dict((msg.split(" ")[0] + msg.split(" ")[1], st) for st, msg in ecb_market.sanity_checks(daily, market))
    assert results["EONIA-"] == "PASS"


def test_empty_200_is_no_data_and_not_retried(monkeypatch):
    calls = []

    class FakeResp:
        status_code, text, url = 200, "  \n", "https://x"

    class FakeSession:
        def get(self, *a, **k):
            calls.append(1)
            return FakeResp()

    with pytest.raises(ecb_api.ECBRequestError, match="no observations"):
        ecb_api.fetch_csv("EON", "D.X", session=FakeSession(), retries=3)
    assert len(calls) == 1


def _session(responses, calls):
    class FakeResp:
        def __init__(self, code, text):
            self.status_code, self.text, self.url = code, text, "https://x"

    class FakeSession:
        def get(self, *a, **k):
            code, text = responses[min(len(calls), len(responses) - 1)]
            calls.append(code)
            return FakeResp(code, text)

    return FakeSession()


def test_5xx_is_retried_then_succeeds():
    calls = []
    sess = _session([(504, "<html>timeout</html>"), (504, "<html></html>"), (200, csvdata(KEY_RATE_ROWS))], calls)
    text, _ = ecb_api.fetch_csv("FM", "D.X", session=sess, sleep=lambda s: None)
    assert calls == [504, 504, 200]
    assert "KEY" in text


def test_5xx_gives_up_with_clean_message():
    calls = []
    sess = _session([(504, "<html>long page</html>")], calls)
    with pytest.raises(ecb_api.ECBRequestError, match="ECB server error") as exc:
        ecb_api.fetch_csv("FM", "D.X", session=sess, retries=3, sleep=lambda s: None)
    assert "<html" not in str(exc.value)
    assert len(calls) == 3


def test_4xx_is_not_retried():
    calls = []
    sess = _session([(400, "bad request")], calls)
    with pytest.raises(ecb_api.ECBRequestError, match="HTTP 400"):
        ecb_api.fetch_csv("FM", "D.X", session=sess, sleep=lambda s: None)
    assert len(calls) == 1


def test_check_window_inside_eonia_lifetime():
    assert ecb_market.CHECK_START["eonia"] < "2022-01-03"


def test_fetch_first_working_falls_back(tmp_path, monkeypatch):
    calls = []

    def fake_fetch(flow, key, start=None, session=None, **kw):
        calls.append((flow, key))
        if flow == "FM":
            raise ecb_api.ECBRequestError("FM: HTTP 404")
        return csvdata([("EON.D.EONIA_TO.RATE", "2020-01-02", -0.45)]), f"https://x/{flow}/{key}"

    monkeypatch.setattr(ecb_api, "fetch_csv", fake_fetch)
    df, rec = ecb_api.fetch_first_working("eonia", ecb_market.SERIES["eonia"], tmp_path)
    assert rec["key_used"].startswith("EON/")
    assert len(calls) == 2
    assert (tmp_path / "manifest.jsonl").exists()
    assert len(list(tmp_path.glob("eonia__*.csv"))) == 1
