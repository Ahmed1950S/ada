"""Chunk 7: scores and tests from the saved forecasts.

Usage (from the project root):
    python scripts/07_evaluate.py [--variant main] [--dry-run]

All models are compared on the same meetings (those where every model has a
forecast and the outcome is known). Writes results/tables/<variant>_*.csv.

Written with Claude (Anthropic); see docs/ai_use.md.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402
from src import scoring as S  # noqa: E402


LICENSED = ("r6b_euribor", "r6d_euribor_level")


def common_sample(f: pd.DataFrame, pcols: list[str]) -> pd.DataFrame:
    f = f[(f["y"] >= 0) & f[pcols].notna().all(axis=1)]
    n_models = f["model"].nunique()
    count = f.groupby("decision_date")["model"].transform("nunique")
    return f[count == n_models]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="main")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--add", help="another variant whose models join the comparison (same target rate)")
    ap.add_argument("--public", action="store_true",
                    help="leave out the Euribor rules, which need licensed data: tables anyone can rebuild")
    args = ap.parse_args()
    base = ROOT / "results"
    src = base / ("dry_run" if args.dry_run else "forecasts") / f"{args.variant}.csv"
    out = base / ("dry_run" if args.dry_run else "tables")
    out.mkdir(parents=True, exist_ok=True)
    f = pd.read_csv(src, parse_dates=["decision_date"])
    label = args.variant
    if args.add:
        extra = pd.read_csv(src.with_name(f"{args.add}.csv"), parse_dates=["decision_date"])
        same = f.merge(extra, on=["decision_date", "horizon"], suffixes=("", "_x"))
        if not np.allclose(same["delta"], same["delta_x"], equal_nan=True):
            raise SystemExit("the two variants do not share the same target")
        f = pd.concat([f, extra], ignore_index=True)
        label = f"{args.variant}_with_{args.add}"
    if args.public:
        f = f[~f["model"].isin(LICENSED)]
        label += "_public"
    pcols = [c for c in f if c[0] == "p" and c[1:].isdigit()]
    k = len(pcols)

    comparisons = list(C.COMPARISONS)
    if (f["model"] == "r6c_market_level").any():      # post hoc: the corrected market rule
        comparisons.append(("3b. vs corrected market (post hoc)",
                            C.ML + ["r4_projection_taylor", "r5_threshold_taylor", "r6_market"], ["r6c_market_level"]))
    scores, tests, counts = [], [], []
    for h, months in C.HORIZONS.items():
        g = common_sample(f[f["horizon"] == h], pcols)
        if g.empty:
            continue
        days = pd.DatetimeIndex(sorted(g["decision_date"].unique()))
        lags = S.overlap_lags(days, months)
        y = g.drop_duplicates("decision_date").set_index("decision_date")["y"].reindex(days)
        delta = g.drop_duplicates("decision_date").set_index("decision_date")["delta"].reindex(days).to_numpy()
        for name, a, b in [("all", 2007, 2100), *C.SUBPERIODS]:
            m = (days.year >= a) & (days.year <= b)
            counts.append({"horizon": h, "period": name, "n": int(m.sum()),
                           **{C.CLASS_NAMES[k][c]: int((y[m] == c).sum()) for c in range(k)}})
        loss, exp = {}, {}
        for model, gm in g.groupby("model"):
            gm = gm.set_index("decision_date").loc[days]
            P = gm[pcols].to_numpy()
            P = P / P.sum(1, keepdims=True)
            loss[model] = S.rps(P, y.to_numpy())
            exp[model] = gm["exp_change"].to_numpy()
            err = delta - exp[model]
            scores.append({"horizon": h, "model": model, "n": len(days), "rps": loss[model].mean(),
                           "log_score": S.log_score(P, y.to_numpy()).mean(), "brier": S.brier(P, y.to_numpy()).mean(),
                           "accuracy": float((P.argmax(1) == y.to_numpy()).mean()),
                           "accuracy_on_moves": float((P.argmax(1) == y.to_numpy())[np.abs(delta) > 1e-9].mean()),
                           "rmse_pp": np.sqrt((err ** 2).mean()), "mae_pp": np.abs(err).mean(),
                           "theil_u": np.sqrt((err ** 2).mean() / (delta ** 2).mean())})
        L = pd.DataFrame(loss, index=days)
        L.to_csv(out / f"{label}_rps_{h}.csv", float_format="%.6f")
        mcs = S.model_confidence_set(L, C.MCS_SIZE, C.MCS_REPS, C.MCS_BLOCK[h], C.SEED)
        for row in scores:
            if row["horizon"] == h:
                row["skill_vs_frequency"] = 1 - row["rps"] / L[C.BENCHMARK].mean() if C.BENCHMARK in L else np.nan
                row["mcs_p"] = mcs[row["model"]]
        pairs = [("0. vs class frequencies", m, C.BENCHMARK) for m in L if m != C.BENCHMARK and C.BENCHMARK in L]
        pairs += [(lab, a, b) for lab, As, Bs in comparisons for a in As for b in Bs if a in L and b in L]
        for lab, a, b in pairs:
            tests.append({"horizon": h, "test": "DM on RPS", "comparison": lab, "a": a, "b": b, "overlap": lags,
                          **S.diebold_mariano(L[a], L[b])})
        if "r3_estimated_taylor" in exp:
            tests.append({"horizon": h, "test": "Clark-West", "comparison": "expected change vs no change",
                          "a": "r3_estimated_taylor", "b": "zero", "overlap": lags,
                          **S.clark_west(delta, np.zeros(len(delta)), exp["r3_estimated_taylor"])})

    s, t, c = pd.DataFrame(scores), pd.DataFrame(tests), pd.DataFrame(counts)
    for name, tab in (("scores", s), ("tests", t), ("counts", c)):
        tab.to_csv(out / f"{label}_{name}.csv", index=False, float_format="%.4f")
    if args.dry_run:
        print("DRY RUN: artificial decisions, these numbers say nothing about the ECB")
    for h in C.HORIZONS:
        if (s["horizon"] == h).any():
            print(f"\nhorizon {h}\n" + s[s["horizon"] == h].drop(columns="horizon").sort_values("rps").round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
