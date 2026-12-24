"""Offline tests for chunks 4-7. No network, no real out-of-sample results.

Written with Claude (Anthropic); see docs/ai_use.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402
from src import dataset, meetings, models, projections, scoring, walkforward  # noqa: E402
from src.ordered import OrderedModel  # noqa: E402

CAL = ROOT / "data" / "manual" / "ecb_decision_dates.csv"
D = pd.Timestamp


# ------------------------------------------------------- calendar, decisions ---
def rates(changes, start="2008-01-01", end="2009-12-31", dfr=3.0, mro=4.0):
    idx = pd.date_range(start, end)
    k = pd.DataFrame({"DFR": dfr, "MRO": mro}, index=idx)
    for day, a, b in changes:
        k.loc[day:, "DFR"] += a
        k.loc[day:, "MRO"] += b
    return k


def test_october_2008_is_a_hold_for_the_dfr_but_a_cut_for_the_operative_rate():
    cal = pd.DataFrame({"decision_date": pd.to_datetime(["2008-10-02", "2008-10-08", "2008-11-06"]), "scheduled": [1, 0, 1]})
    k = rates([("2008-10-08", -0.5, 0), ("2008-10-09", 0.5, 0), ("2008-10-15", 0, -0.5), ("2008-11-12", -0.5, -0.5)])
    d = meetings.decisions(cal, k)
    assert d["d_dfr"].tolist() == [0.0, 0.0, -0.5]
    assert d["d_mro"].tolist() == [0.0, -0.5, -0.5]
    assert d["dfr"].tolist() == [3.0, 3.0, 3.0]
    assert meetings.target_change(d, "operative").tolist() == [0.0, -0.5, -0.5]


def test_recent_decision_is_unknown_until_the_rate_series_covers_it():
    cal = pd.DataFrame({"decision_date": pd.to_datetime(["2009-11-05", "2009-12-29"]), "scheduled": 1})
    d = meetings.decisions(cal, rates([]))
    assert d["d_dfr"].iloc[0] == 0.0 and np.isnan(d["d_dfr"].iloc[1])


def test_horizon_targets_include_own_decision_and_stop_at_the_data_end():
    idx = pd.to_datetime(["2020-01-10", "2020-02-10", "2020-03-10", "2020-06-10"])
    d = pd.DataFrame(index=idx)
    ch = pd.Series([0.25, 0.0, -0.5, 0.25], index=idx)
    t = meetings.add_targets(d, ch, {"next": None, "3m": 3}, "2020-06-30")
    assert t["delta_next"].tolist() == [0.25, 0.0, -0.5, 0.25]
    assert t["delta_3m"].tolist()[:3] == [-0.25, -0.5, -0.25]     # 10 June is inside the third window
    assert np.isnan(t["delta_3m"].iloc[3])


def test_calendar_parser_handles_unclosed_dd_and_other_releases():
    html = ('<dt isoDate="2022-12-15"><div class="date">15 December 2022</div></dt><dd><div class="title">'
            '<a href="/x"  >Monetary policy decisions</a></div><dl>'
            '<dt isoDate="2022-12-15"><div/></dt><dd><div class="title"><a href="/y">Combined monetary policy decisions and statement</a></div></dd></dl>'
            '<dt isoDate="2022-11-01"><div/></dt><dd><div class="title"><a href="/z">Other release</a></div></dd>')
    assert meetings.parse_index(html, 2022) == ["2022-12-15"]


def test_calendar_file_is_sane():
    cal = meetings.load_calendar(CAL)
    n = cal["decision_date"].dt.year.value_counts()
    assert n[2002] == 12 and n[2008] == 13 and all(n[y] == 8 for y in range(2015, 2027))
    assert set(cal.loc[cal["scheduled"] == 0, "decision_date"]) == {D("2001-09-17"), D("2008-10-08")}


# ------------------------------------------------------------- projections ---
@pytest.fixture
def mpd():
    # values read from the ECB Data Portal on 23 Dec 2026
    v = {"A00": {1999: 1.1, 2000: 2.4, 2001: 2.3, 2002: 1.9}, "W02": {2001: 2.7, 2002: 1.8, 2003: 1.6, 2004: 1.7},
         "S03": {2002: 2.3, 2003: 2.1, 2004: 1.5, 2005: 1.5}, "S04": {2003: 2.1, 2004: 2.2, 2005: 1.8, 2006: 1.7},
         "S26": {2025: 2.1, 2026: 3.0, 2027: 2.5, 2028: 2.1}, "A26": {2025: 2.1, 2026: 3.1, 2027: 3.1, 2028: 2.3, 2029: 2.0}}
    return pd.DataFrame([{"item": "HIC", "round": r, "year": y, "value": x} for r, d in v.items() for y, x in d.items()])


def test_projection_rounds_are_used_only_when_public(mpd):
    cal = pd.DatetimeIndex(meetings.load_calendar(CAL)["decision_date"])
    t = projections.round_table(mpd["round"].unique(), cal).set_index("round")
    assert t.loc["A00", "presented"] == D("2000-12-14") and t.loc["A00", "public_from"] == D("2001-01-01")
    assert t.loc[["W02", "S03"], "public_from"].isna().all()       # never published in real time
    assert t.loc["S04", "public_from"] == D("2004-09-03")
    tt = t.reset_index()
    # the December 2026 decision may only see the September round
    pub = projections.projections_at(mpd, tt, D("2026-12-17"), "public")
    pre = projections.projections_at(mpd, tt, D("2026-12-17"), "presented")
    assert pub["round"] == "S26" and pre["round"] == "A26"
    assert 2.1 < pub["proj_hicp"] < 2.5 and pre["proj_hicp"] > pub["proj_hicp"]
    assert projections.projections_at(mpd, tt, D("2026-10-29"), "presented")["round"] is None


def test_constant_horizon_interpolation():
    y, v = np.array([2020, 2021]), np.array([1.0, 2.0])
    assert projections.at_horizon(y, v, D("2019-07-01")) == pytest.approx(1.0)
    assert projections.at_horizon(y, v, D("2020-01-01")) == pytest.approx(1.5, abs=0.01)
    assert projections.at_horizon(y, v, D("2021-05-01")) == 2.0    # beyond the last year: held


# ----------------------------------------------------------------- dataset ---
def test_asof_never_looks_ahead_and_expires():
    s = pd.Series([1.0, 2.0], index=pd.to_datetime(["2020-01-01", "2020-01-10"]))
    got = dataset.asof(s, pd.to_datetime(["2019-12-31", "2020-01-09", "2020-01-10", "2020-03-01"]))
    assert np.isnan(got[0]) and got[1] == 1.0 and got[2] == 2.0 and np.isnan(got[3])


def test_classes():
    x = [-1.0, -0.5, -0.25, -0.1, 0.0, 0.25, 0.5, np.nan]
    assert dataset.to_class(x, 3).tolist() == [0, 0, 0, 0, 1, 2, 2, -1]
    assert dataset.to_class(x, 5).tolist() == [0, 0, 1, 1, 2, 3, 4, -1]


def test_part_c_projections_are_not_a_forecasting_feature():
    used = set(C.FEATURES + C.TAYLOR + C.PROJECTION)
    assert not [c for c in used if c.startswith(("projc_", "mkt_", "eur_", "delta_", "d_dfr", "d_mro"))]


# ------------------------------------------------------------------ models ---
def simulate(n=600, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 2))
    s = X @ [1.0, -0.5] + rng.standard_normal(n)
    return X, np.digitize(s, [-1.2, 1.0])


@pytest.mark.parametrize("link", ["probit", "logit"])
def test_ordered_model_matches_statsmodels(link):
    from statsmodels.miscmodels.ordinal_model import OrderedModel as SM

    X, y = simulate()
    ours = OrderedModel(3, link).fit(X, y)
    ref = SM(y, X, distr=link).fit(method="bfgs", disp=False)
    assert ours.beta_raw_ == pytest.approx(ref.params[:2], abs=5e-3)
    assert ours.predict_proba(X) == pytest.approx(np.asarray(ref.predict(X)), abs=2e-3)


def test_ordered_model_gradient():
    from scipy.optimize import approx_fprime

    X, y = simulate(80)
    m = OrderedModel(3, "logit")
    th = np.array([-1.0, 0.3, 0.5, 0.2, 0.1, 0.4])
    f = lambda t: m._loss(t, X, y, 2, 0.05, 0.1)[0]  # noqa: E731
    assert m._loss(th, X, y, 2, 0.05, 0.1)[1] == pytest.approx(approx_fprime(th, f, 1e-7), abs=1e-4)


def test_strong_l1_penalty_removes_all_slopes():
    X, y = simulate()
    m = OrderedModel(3, "logit", lam=5.0, alpha=1.0).fit(X, y)
    assert np.abs(m.beta_).max() < 1e-6
    assert m.predict_proba(X[:1])[0] == pytest.approx(np.bincount(y) / len(y), abs=5e-3)


def test_market_rule_is_symmetric_and_fits_without_any_cut():
    rng = np.random.default_rng(1)
    x = rng.uniform(-0.05, 0.4, 60)[:, None]
    y = np.where(x[:, 0] + 0.1 * rng.standard_normal(60) > 0.2, 2, 1)     # hikes only
    m = OrderedModel(3, symmetric=True).fit(x, y)
    up, down = m.predict_proba([[0.3]])[0], m.predict_proba([[-0.3]])[0]
    assert up == pytest.approx(down[::-1]) and up[2] > 0.5


def test_unseen_class_gets_zero():
    X, y = simulate()
    p = OrderedModel(5).fit(X, y + 1).predict_proba(X[:3])
    assert (p[:, [0, 4]] == 0).all() and p.sum(1) == pytest.approx(np.ones(3))


# ------------------------------------------------------------ walk-forward ---
def test_purge_uses_only_targets_known_before_the_meeting():
    end = np.array(["2020-01-10", "2020-06-01", "2020-06-02"], "datetime64[ns]")
    tr = walkforward.training_rows(end, np.array([True, True, True]), D("2020-06-01"))
    assert tr.tolist() == [0]


def toy_frame(n=130):
    idx = pd.date_range("2000-01-06", periods=n, freq="35D")
    rng = np.random.default_rng(3)
    x = rng.standard_normal(n)
    delta = np.where(x > 1, 0.25, np.where(x < -1, -0.25, 0.0))
    df = pd.DataFrame({f: rng.standard_normal(n) for f in C.FEATURES}, index=idx)
    df["hicp_yoy"] = x
    df["delta_next"], df["end_next"] = delta, idx
    return df


@pytest.mark.parametrize("name", ["r3_estimated_taylor", "ml_enet", "ml_gb"])
def test_future_data_cannot_change_a_forecast(name, monkeypatch):
    monkeypatch.setattr(C, "FIRST_FORECAST", "2010-06-01")
    df = toy_frame()
    a = walkforward.run_one(df, name, "next", 3, C.FEATURES)
    cut = a["decision_date"].iloc[len(a) // 2]
    fut = df.copy()
    fut.loc[fut.index > cut, C.FEATURES] = 99.0            # corrupt everything after `cut`
    fut.loc[fut.index >= cut, "delta_next"] = 0.25         # and all outcomes from `cut` on
    b = walkforward.run_one(fut, name, "next", 3, C.FEATURES)
    same = a["decision_date"] <= cut
    p = ["p0", "p1", "p2"]
    assert a.loc[same, p].to_numpy() == pytest.approx(b.loc[same, p].to_numpy())


# ----------------------------------------------------------------- scoring ---
def test_rps_rewards_near_misses():
    y = np.array([2])
    near, far = scoring.rps([[0.0, 1.0, 0.0]], y), scoring.rps([[1.0, 0.0, 0.0]], y)
    assert near[0] == 0.5 and far[0] == 1.0 and scoring.rps([[0, 0, 1.0]], y)[0] == 0.0


def test_overlap_lags():
    d = pd.DatetimeIndex(pd.date_range("2020-01-02", periods=24, freq="MS") + pd.Timedelta(days=1))
    assert scoring.overlap_lags(d, None) == 0 and scoring.overlap_lags(d, 3) == 3


def test_dm_size_under_overlap():
    """MA(3) loss differences with zero mean: rejection rate stays near 5%."""
    rng = np.random.default_rng(0)
    rej = 0
    for _ in range(400):
        e = rng.standard_normal(193)
        d = e[3:] + e[2:-1] + e[1:-2] + e[:-3]
        rej += scoring.diebold_mariano(d, np.zeros(190))["p"] < 0.05
    assert rej / 400 < 0.09


def test_models_registry_builds():
    for name in models.MODELS:
        assert models.build(name, 3, "next", C.FEATURES) is not None
    assert models.build("r6b_euribor", 3, "12m", C.FEATURES) is None


# ------------------------------------------- added after the first real run ---
def test_processed_data_has_every_feature_and_no_licensed_column():
    path = ROOT / "data" / "processed" / "meetings.csv"
    if not path.exists():
        pytest.skip("dataset not built")
    cols = set(dataset.select_rate(pd.read_csv(path, nrows=5), "operative").columns)
    assert set(C.FEATURES) <= cols
    assert not [c for c in cols if c.startswith(("eur_", "eurl_"))]


def test_level_signal_sees_a_move_priced_for_the_next_meeting():
    """Flat curve at 0, then the 3-month rate jumps by 0.2 while overnight does not."""
    idx = pd.bdate_range("2020-01-01", periods=300)
    m = pd.DataFrame({"eonia": 0.0, "estr": np.nan, "yc_aaa_sr_3m": 0.0}, index=idx)
    for c, v in zip(("beta0", "beta1", "beta2", "beta3", "tau1", "tau2"), (0.0, 0, 0, 0, 1.0, 10.0)):
        m[f"yc_aaa_{c}"] = v
    m.loc[idx[-3]:, ["yc_aaa_sr_3m", "yc_aaa_beta0"]] = 0.2
    assert dataset.market_level_signals(m)["mktl_next"].iloc[-1] == pytest.approx(0.2)
    assert dataset.market_signals(m)["mkt_next"].iloc[-1] == pytest.approx(0.0)     # the registered flaw


def test_council_sees_the_round_presented_at_the_meeting(mpd):
    cal = pd.DatetimeIndex(meetings.load_calendar(CAL)["decision_date"])
    t = projections.round_table(mpd["round"].unique(), cal)
    assert projections.projections_at(mpd, t, D("2026-12-17"), "council")["round"] == "A26"
    assert projections.projections_at(mpd, t, D("2026-10-29"), "council")["round"] == "S26"


def test_shapley_adds_up_and_matches_a_linear_model():
    from src.reaction import group_shapley

    rng = np.random.default_rng(0)
    B, x = rng.standard_normal((50, 4)), np.array([1.0, 2.0, -1.0, 0.5])
    w = np.array([1.0, -2.0, 0.5, 3.0])
    phi, base = group_shapley(lambda X: X @ w, x, B, [[0, 1], [2], [3]])
    want = w * (x - B.mean(0))
    assert phi == pytest.approx([want[0] + want[1], want[2], want[3]])
    assert base + phi.sum() == pytest.approx(x @ w)


def test_ale_recovers_a_linear_effect_with_correlated_inputs():
    from src.reaction import ale_1d

    rng = np.random.default_rng(0)
    a = rng.standard_normal(500)
    X = np.column_stack([a, a + 0.1 * rng.standard_normal(500)])
    edges = np.quantile(a, np.linspace(0, 1, 11))
    curve = ale_1d(lambda Z: 2 * Z[:, 0] - Z[:, 1], X, 0, edges)
    assert np.diff(curve) == pytest.approx(2 * np.diff(edges))


def test_break_test_finds_a_break_and_not_a_false_one():
    from src.reaction import lr_break

    rng = np.random.default_rng(2)
    x = rng.standard_normal((240, 1))
    same = np.digitize(1.0 * x[:, 0] + rng.standard_normal(240), [-1, 1])
    slope = np.where(np.arange(240) < 120, 2.0, -2.0)
    broken = np.digitize(slope * x[:, 0] + rng.standard_normal(240), [-1, 1])
    assert lr_break(x, same, 120, 3, 99, 0)["p_boot"] > 0.05
    assert lr_break(x, broken, 120, 3, 99, 0)["p_boot"] <= 0.02


def test_event_count_is_binomial_for_equal_probabilities():
    from scipy.stats import binom

    from src.reaction import event_count

    assert event_count([0.3] * 5) == pytest.approx(binom.pmf(np.arange(6), 5, 0.3))
