"""Chunk 9, Part C: the reaction function (descriptive, full sample).

Usage (from the project root):
    python scripts/09_reaction_function.py       # about 5 minutes on 2 cores

Uses the projections the Governing Council had on the table (projc_*), not the
ones the public had. Target: the headline rate. Writes results/tables/c_*.csv.
This is a predictive reaction function, not a causal one.

Written with Claude (Anthropic); see docs/ai_use.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402
from src import dataset, models  # noqa: E402
from src import reaction as R  # noqa: E402
from src.ordered import OrderedModel  # noqa: E402

OUT = ROOT / "results" / "tables"
FEATS = [{"proj_hicp": "projc_hicp", "proj_gdp": "projc_gdp"}.get(f, f) for f in C.FEATURES]
WINDOW = 80            # meetings in the rolling probit
ALE_VARS = ["projc_hicp", "hicp_yoy", "d_unemp_12m"]


def load() -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(ROOT / "data/processed/meetings.csv", parse_dates=["decision_date", "end_next"]).set_index("decision_date")
    df = dataset.select_rate(df, C.VARIANTS[C.HEADLINE]["rate"])
    df = df[df["delta_next"].notna()]
    df["projc_above"] = (df["projc_hicp"] - C.KINK_AT).clip(lower=0)
    return df, dataset.to_class(df["delta_next"], 3)


def forest(df, y):
    m = models.TunedML(3, FEATS, "rf")
    m.fit(df, y, df["end_next"].to_numpy("datetime64[ns]"), retune=True)
    return m


def balance(m):
    """P(hike) - P(cut) as a function of a feature matrix."""
    def f(X):
        P = m._proba(m.fitted, X)
        return P[:, 2] - P[:, 0]
    return f


def ale_curves(df, y, edges, rows=None, best=None):
    d, yy = (df, y) if rows is None else (df.iloc[rows], y[rows])
    m = models.TunedML(3, FEATS, "rf")
    if best is None:
        m.fit(d, yy, d["end_next"].to_numpy("datetime64[ns]"), retune=True)
    else:
        m.best = best
        m.fit(d, yy, None, retune=False)
    X = d[FEATS].to_numpy(float)
    return m, {v: R.ale_1d(balance(m), X, FEATS.index(v), edges[v]) for v in edges}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    df, y = load()

    # 1. Break tests at the dates fixed in the action plan
    rows = []
    for day, why in C.BREAKS.items():
        i = int(df.index.searchsorted(pd.Timestamp(day)))
        moves = [int((y[:i] != 1).sum()), int((y[i:] != 1).sum())]
        rows.append({"break": day, "event": why, **R.lr_break(df[C.C_RULE], y, i, 3, C.BOOT_REPS, C.SEED),
                     "moves_before": moves[0], "moves_after": moves[1]})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "c_breaks.csv", index=False, float_format="%.4f")
    print("Break tests, ordered probit on", C.C_RULE, "\n" + t.round(3).to_string(index=False))

    # 2. Rolling ordered probit
    rows = []
    for i in range(WINDOW, len(df) + 1):
        w = slice(i - WINDOW, i)
        if len(np.unique(y[w])) < 3:
            continue                                   # a class is missing: slopes not comparable
        m = OrderedModel(3).fit(df[C.C_RULE].iloc[w], y[w])
        rows.append({"window_end": df.index[i - 1].date(), **dict(zip(C.C_RULE, m.beta_raw_))})
    pd.DataFrame(rows).to_csv(OUT / "c_rolling_probit.csv", index=False, float_format="%.4f")

    # 3. Taylor principle: OLS inertial rule on the rate level
    after = df["dfr"] + df["d_dfr"]
    lb = (df.index >= "2014-06-05") & (df.index < "2022-07-21")
    rows = []
    for name, keep in [("full sample", np.ones(len(df), bool)), ("without negative-rate years", ~lb),
                       ("2001 to 2008", df.index < "2008-10-08"), ("from July 2021", df.index >= "2021-07-08")]:
        for infl in ("hicp_yoy", "projc_hicp"):
            d = df[keep]
            rows.append({"sample": name, "inflation": infl,
                         **R.inertial_taylor(after[keep], d["dfr"], d[infl], d["d_unemp_12m"], lags=8)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "c_taylor_principle.csv", index=False, float_format="%.4f")
    print("\nInertial Taylor rule (long_run > 1 is the Taylor principle)\n" + t.round(2).to_string(index=False))

    # 4. ALE of the forest with block-bootstrap bands, next to the threshold probit
    edges = {v: np.unique(np.quantile(df[v], np.linspace(0, 1, 13))) for v in ALE_VARS}
    m, base = ale_curves(df, y, edges)
    rng = np.random.default_rng(C.SEED)
    picks = [R.block_sample(len(df), C.BOOT_BLOCK, rng) for _ in range(200)]
    boot = Parallel(n_jobs=-1)(delayed(ale_curves)(df, y, edges, r, m.best) for r in picks)
    rule_cols = ["projc_hicp", "projc_gdp", "dfr", "projc_above"]
    rule = OrderedModel(3).fit(df[rule_cols], y)

    def rule_balance(X):
        X = np.column_stack([X, np.clip(X[:, 0] - C.KINK_AT, 0, None)])
        P = rule.predict_proba(X)
        return P[:, 2] - P[:, 0]

    rule_curve = R.ale_1d(rule_balance, df[rule_cols[:3]].to_numpy(float), 0, edges["projc_hicp"])
    rows = []
    for v in edges:
        B = np.array([b[1][v] for b in boot])
        for j, x in enumerate(edges[v]):
            rows.append({"variable": v, "x": x, "forest": base[v][j], "lo": np.quantile(B[:, j], 0.05),
                         "hi": np.quantile(B[:, j], 0.95), "threshold_probit": rule_curve[j] if v == "projc_hicp" else np.nan})
    pd.DataFrame(rows).to_csv(OUT / "c_ale.csv", index=False, float_format="%.4f")
    print(f"\nForest settings: {m.best}\nThreshold probit slopes per pp:", dict(zip(rule_cols, rule.beta_raw_.round(2))))

    # 5. 2022 against 2026: exact Shapley values for groups of variables
    X = df[FEATS].to_numpy(float)
    groups = [[FEATS.index(f) for f in g] for g in C.SHAP_GROUPS.values()]
    assert sorted(sum(groups, [])) == list(range(len(FEATS)))
    f = balance(m)
    days = [i for i, d in enumerate(df.index) if d.year in (2022, 2026)]
    got = Parallel(n_jobs=-1)(delayed(R.group_shapley)(f, X[i], X, groups) for i in days)
    s = pd.DataFrame([phi for phi, _ in got], columns=list(C.SHAP_GROUPS), index=df.index[days])
    s["baseline"] = [b for _, b in got]
    s["balance"] = f(X[days])
    s["decision_pp"] = df["delta_next"].iloc[days]
    s.to_csv(OUT / "c_shapley.csv", float_format="%.4f")
    print("\nShapley values, mean over meetings with a hike\n"
          + s[s["decision_pp"] > 0].groupby(lambda d: d.year).mean().T.round(3).to_string())

    # 6. Did the reaction change, or the projections? Rules estimated on data up
    #    to December 2025, given what the Council had in front of it in 2026.
    old = df.index < "2026-01-01"
    probit = OrderedModel(3).fit(df.loc[old, C.C_RULE], y[old])
    kink = OrderedModel(3).fit(df.loc[old, rule_cols], y[old])
    rf = forest(df[old], y[old])
    new = df[df.index.year.isin([2022, 2026])]
    t = new[["projc_round", "projc_hicp", "hicp_yoy", "energy_yoy", "services_yoy", "wages_yoy", "dfr", "delta_next"]].copy()
    t["p_hike_probit"] = probit.predict_proba(new[C.C_RULE])[:, 2]
    t["p_hike_threshold"] = kink.predict_proba(new[rule_cols])[:, 2]
    t["p_hike_forest"] = rf._proba(rf.fitted, new[FEATS].to_numpy(float))[:, 2]
    t.to_csv(OUT / "c_2022_2026.csv", float_format="%.4f")
    print("\nHike probability from rules estimated up to December 2025\n" + t.round(2).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
