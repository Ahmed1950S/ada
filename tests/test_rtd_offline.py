"""Offline tests for the RTD vintage rebuild (chunk 3). No network."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import rtd  # noqa: E402

HEADER = "KEY,FREQ,TIME_PERIOD,OBS_VALUE,OBS_STATUS,TITLE,ACTION,VALID_FROM,VALID_TO"


def hist(rows):
    """rows: (period, value, action, valid_from, valid_to)"""
    lines = [HEADER]
    for p, v, a, vf, vt in rows:
        lines.append(f"RTD.M.S0.N.P_C_OV.X,M,{p},{v},A,HICP,{a},{vf},{vt}")
    return "\n".join(lines) + "\n"


def ts(day, time="15:30:00", tz="+01:00"):
    return f"{day}T{time}.000{tz}"


def test_parse_and_snapshot_with_revision_and_delete():
    text = hist([
        ("2020-01", "100.0", "Replace", ts("2020-02-05"), ""),
        ("2020-01", "100.4", "Replace", ts("2020-03-04"), ""),          # revision
        ("2020-02", "101.0", "Replace", ts("2020-03-04"), ""),
        ("2020-02", "", "Delete", ts("2020-03-04"), ts("2020-04-01")),  # removed later
    ])
    ev = rtd.parse_history(text)
    assert list(ev["action"]) == ["Replace", "Replace", "Replace", "Delete"]
    s1 = rtd.snapshot(ev, pd.Timestamp("2020-02-05"))
    assert s1.to_dict() == {pd.Period("2020-01", "M"): 100.0}
    s2 = rtd.snapshot(ev, pd.Timestamp("2020-03-04"))
    assert s2[pd.Period("2020-01", "M")] == 100.4 and s2[pd.Period("2020-02", "M")] == 101.0
    s3 = rtd.snapshot(ev, pd.Timestamp("2020-04-01"))
    assert pd.Period("2020-02", "M") not in s3.index  # deleted
    assert rtd.snapshot(ev, pd.Timestamp("2020-02-04")).empty  # before any publication


def test_same_day_resend_keeps_values():
    # Delete at 15:30:00 and re-send at 15:30:01 on the same day:
    # comparing dates only would wrongly empty this vintage.
    text = hist([
        ("2021-01", "1.0", "Replace", ts("2021-01-10"), ""),
        ("2021-01", "", "Delete", ts("2021-01-10"), ts("2021-01-20", "15:30:00")),
        ("2021-01", "1.1", "Replace", ts("2021-01-20", "15:30:01"), ""),
    ])
    ev = rtd.parse_history(text)
    s = rtd.snapshot(ev, pd.Timestamp("2021-01-20"))
    assert s[pd.Period("2021-01", "M")] == 1.1


def test_vintage_day_is_local_date():
    # 23:30 UTC on 1 March = 00:30 on 2 March in Frankfurt.
    text = hist([("2020-01", "5", "Replace", "2020-03-01T23:30:00.000+00:00", "")])
    ev = rtd.parse_history(text)
    assert rtd.vintage_dates({"x": ev}) == [pd.Timestamp("2020-03-02")]
    assert rtd.snapshot(ev, pd.Timestamp("2020-03-01")).empty


def test_float_parsing_exact():
    text = hist([("2020-01", "83.75055", "Replace", ts("2020-02-05"), "")])
    assert rtd.parse_history(text)["value"].iloc[0] == 83.75055


def test_unknown_action_and_truncation_rejected():
    with pytest.raises(ValueError, match="unknown ACTION"):
        rtd.parse_history(hist([("2020-01", "1", "Merge", ts("2020-02-05"), "")]))
    good = hist([("2020-01", "1", "Replace", ts("2020-02-05"), "")] * 3)
    truncated = good[: good.rfind(",Replace")]  # cut inside the last row
    with pytest.raises(Exception):
        rtd.check_complete(truncated)
    rtd.check_complete(good)


def test_yoy_inside_vintage_survives_rebasing():
    # Same economy, two vintages with different index bases: y/y must agree.
    periods = pd.period_range("2019-01", "2020-12", freq="M")
    level = pd.Series(np.linspace(100, 104, len(periods)), index=periods)
    rebased = level * 1.37
    f1 = rtd.features_for_vintage({"hicp_idx": level}, pd.Timestamp("2021-01-15"))
    f2 = rtd.features_for_vintage({"hicp_idx": rebased}, pd.Timestamp("2021-01-15"))
    assert f1["hicp_calc_yoy"] == pytest.approx(f2["hicp_calc_yoy"])
    assert f1["hicp_calc_yoy_period"] == "2020-12" and f1["hicp_calc_yoy_age"] == 1.0


def test_quarterly_yoy_and_age():
    s = pd.Series([100, 101, 102, 103, 104.0], index=pd.period_range("2019Q1", "2020Q1", freq="Q"))
    f = rtd.features_for_vintage({"gdp_real": s}, pd.Timestamp("2020-06-03"))
    assert f["gdp_yoy"] == pytest.approx(4.0) and f["gdp_yoy_age"] == 1.0


def test_slack_measures():
    idx = pd.period_range("1995-01", "2020-12", freq="M")
    u = pd.Series(np.linspace(11, 7, len(idx)), index=idx)
    u.iloc[-1] += 1.0
    assert rtd.d_unemp(u, 12) == pytest.approx(u.iloc[-1] - u.iloc[-13])
    assert np.isnan(rtd.d_unemp(u.iloc[:5], 12))
    gap = rtd.unemployment_gap_roll(u)
    assert gap == pytest.approx(u.iloc[-1] - u.iloc[-120:].mean())
    f = rtd.features_for_vintage({"unemp": u}, pd.Timestamp("2021-02-10"), {"unemp"})
    assert f["og_okun"] == pytest.approx(-rtd.OKUN * gap)
    assert f["unemp_pseudo_rt"] is True and f["esi_pseudo_rt"] is False
    assert "unemp_gap_hp" not in f  # dropped by decision


def _snaps(last_by_day, start="2023-01"):
    """vintage day -> {'unemp': series ending at the given period}, values = month number"""
    out = {}
    for day, last in last_by_day.items():
        idx = pd.period_range(start, last, freq="M")
        out[pd.Timestamp(day)] = {"unemp": pd.Series([float(p.month) + 0.1 * (pd.Timestamp(day).month)
                                                      for p in idx], index=idx)}
    return out


def test_patch_stale_fills_from_next_good_vintage():
    snaps = _snaps({"2024-03-06": "2024-01", "2024-06-05": "2024-01", "2024-09-11": "2024-01",
                    "2024-12-11": "2024-10"})
    days = sorted(snaps)
    log = rtd.patch_stale(snaps, days, "unemp", max_age=3, lag=2)
    assert [e["vintage"] for e in log] == [pd.Timestamp("2024-06-05"), pd.Timestamp("2024-09-11")]
    jun = snaps[pd.Timestamp("2024-06-05")]["unemp"]
    assert jun.index[-1] == pd.Period("2024-04", "M")  # June minus a 2-month lag
    assert jun[pd.Period("2024-01", "M")] == pytest.approx(1 + 0.6)   # own value kept
    assert jun[pd.Period("2024-02", "M")] == pytest.approx(2 + 1.2)   # filled from December vintage
    assert log[1]["months_filled"] == 6 and log[1]["age_after"] == 2
    assert snaps[pd.Timestamp("2024-03-06")]["unemp"].index[-1] == pd.Period("2024-01", "M")  # not stale


def test_patch_stale_without_later_good_vintage():
    snaps = _snaps({"2024-03-06": "2024-01", "2024-09-11": "2024-01"})
    log = rtd.patch_stale(snaps, sorted(snaps), "unemp", max_age=3, lag=2)
    assert log == [{"series": "unemp", "vintage": pd.Timestamp("2024-09-11"), "age_before": 8,
                    "source_vintage": None, "months_filled": 0}]


def test_typical_age():
    snaps = _snaps({"2016-03-06": "2016-01", "2016-06-05": "2016-04", "2016-09-11": "2016-06"}, start="2015-01")
    assert rtd.typical_age(snaps, sorted(snaps), "unemp") == 2


def test_revision_stats():
    rows = []
    for v, vals in [("2020-01-10", {"2019-11": 7.0}),
                    ("2020-04-10", {"2019-11": 7.2, "2020-02": 7.0}),
                    ("2021-01-10", {"2019-11": 7.3, "2020-02": 6.9})]:
        for p, x in vals.items():
            rows.append({"series": "unemp", "vintage": v, "period": p, "value": x})
    rs = rtd.revision_stats(pd.DataFrame(rows), "unemp", horizons=(3, 12)).set_index("horizon_months")
    assert rs.at[3, "n"] == 2 and rs.at[3, "mean"] == pytest.approx((0.2 - 0.1) / 2)
    assert rs.at[12, "n"] == 1 and rs.at[12, "mean_abs"] == pytest.approx(0.3)


def test_hp_gap_is_gone():
    assert not hasattr(rtd, "hp_trend")


def test_all_vintages_long_table():
    text = hist([
        ("2020-01", "1", "Replace", ts("2020-02-05"), ""),
        ("2020-02", "2", "Replace", ts("2020-03-04"), ""),
    ])
    ev = rtd.parse_history(text)
    days = rtd.vintage_dates({"x": ev})
    lv = rtd.all_vintages(ev, days)
    assert lv.groupby("vintage").size().tolist() == [1, 2]
