"""Chunk 12: is 2026 special, or does a fixed rule fail every time?

For each year, the ordered-probit rule is estimated on all earlier meetings
and given what the Council had in front of it that year. The distribution of
the number of hikes and cuts it implies (Poisson-binomial) is compared with
what happened. Post hoc: written after the 2026 result was known.

The meetings of a year are treated as independent given the inputs and the
estimated slopes as known, so the p-values are too small. Read them as a
common scale for comparing years, not as exact tests.

Usage: python scripts/12_rule_surprises.py    -> results/tables/c_surprise_*.csv

Written with Claude (Anthropic); see docs/ai_use.md.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402
from src import reaction as R  # noqa: E402
from src.ordered import OrderedModel  # noqa: E402

spec = importlib.util.spec_from_file_location("part_c", ROOT / "scripts" / "09_reaction_function.py")
part_c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(part_c)

FIRST_YEAR = 2006      # the years BEFORE it must contain cuts, holds and hikes; the first hike in the sample is December 2005
OUT = ROOT / "results" / "tables"


def two_sided(p: np.ndarray, seen: int) -> float:
    d = R.event_count(p)
    return float(min(1.0, 2 * min(d[seen:].sum(), d[: seen + 1].sum())))


def main() -> int:
    df, y = part_c.load()
    year = df.index.year.to_numpy()

    rows = []
    for t in range(FIRST_YEAR, year.max() + 1):
        a, b = year < t, year == t
        P = OrderedModel(3).fit(df.loc[a, C.C_RULE], y[a]).predict_proba(df.loc[b, C.C_RULE])
        cuts, hikes = int((y[b] == 0).sum()), int((y[b] == 2).sum())
        pc, ph = two_sided(P[:, 0], cuts), two_sided(P[:, 2], hikes)
        rows.append({"year": t, "meetings": int(b.sum()), "hikes": hikes, "hikes_implied": P[:, 2].sum(), "p_hikes": ph,
                     "cuts": cuts, "cuts_implied": P[:, 0].sum(), "p_cuts": pc, "surprise": min(1.0, 2 * min(pc, ph)) < 0.05})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "c_surprise_by_year.csv", index=False, float_format="%.4f")
    print(t.round(3).to_string(index=False))
    print(f"\nyears the rule rejects at 5%: {int(t['surprise'].sum())} of {len(t)}")

    # 2026 under other specifications, all estimated on data up to 2025
    old, new = year < 2026, year == 2026
    hikes = int((y[new] == 2).sum())
    base = C.C_RULE
    specs = {
        "Baseline rule": (base, old),
        "Without the policy rate": (["projc_hicp", "projc_gdp"], old),
        "With current inflation": (base + ["hicp_yoy"], old),
        "With energy inflation": (base + ["energy_yoy"], old),
        "With the sign of the last move": (base + ["last_move_sign"], old),
        "Estimated from June 2014": (base, old & (df.index >= "2014-06-05")),
        "Estimated from July 2021": (base, old & (df.index >= "2021-07-08")),
    }
    rows = []
    for name, (cols, keep) in specs.items():
        p = OrderedModel(3).fit(df.loc[keep, cols], y[keep]).predict_proba(df.loc[new, cols])[:, 2]
        rows.append({"rule": name, "hikes": hikes, "hikes_implied": p.sum(), "p_at_least_as_many": R.event_count(p)[hikes:].sum()})
    m = part_c.forest(df[old], y[old])
    p = m._proba(m.fitted, df.loc[new, part_c.FEATS].to_numpy(float))[:, 2]
    rows.append({"rule": "Random forest, all features", "hikes": hikes, "hikes_implied": p.sum(), "p_at_least_as_many": R.event_count(p)[hikes:].sum()})
    # parameter uncertainty of the baseline
    rng, draws = np.random.default_rng(C.SEED), []
    X, yo = df.loc[old, base].to_numpy(float), y[old]
    while len(draws) < 500:
        r = R.block_sample(len(yo), C.BOOT_BLOCK, rng)
        if len(np.unique(yo[r])) == 3:
            p = OrderedModel(3).fit(X[r], yo[r]).predict_proba(df.loc[new, base])[:, 2]
            draws.append((p.sum(), R.event_count(p)[hikes:].sum()))
    draws = np.array(draws)
    rows.append({"rule": "Baseline, averaged over parameter uncertainty", "hikes": hikes,
                 "hikes_implied": draws[:, 0].mean(), "p_at_least_as_many": draws[:, 1].mean()})
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "c_surprise_2026.csv", index=False, float_format="%.4f")
    print("\n2026 under other rules\n" + s.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
