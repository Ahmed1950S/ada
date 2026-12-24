"""How much do the boosting scores depend on the random seed?

Usage: python scripts/11_boosting_seeds.py    -> results/tables/boosting_seeds.csv
About 7 minutes on 2 cores. A gap between two models smaller than the spread
across seeds is not a ranking. Post hoc, headline target.

Written with Claude (Anthropic); see docs/ai_use.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config as C  # noqa: E402
from src import dataset, scoring, walkforward  # noqa: E402


def one(df, seed, h):
    C.SEED = seed          # models.py reads the seed when a model is built
    o = walkforward.run_one(df, "ml_gb", h, 3, C.FEATURES)
    o = o[o["y"] >= 0]
    return {"seed": seed, "horizon": h, "rps": scoring.rps(o[["p0", "p1", "p2"]].to_numpy(), o["y"].to_numpy()).mean()}


def main() -> int:
    dates = ["decision_date"] + [f"end_{h}" for h in C.HORIZONS]
    df = pd.read_csv(ROOT / "data/processed/meetings.csv", parse_dates=dates).set_index("decision_date")
    df = dataset.select_rate(df, C.VARIANTS[C.HEADLINE]["rate"])
    rows = Parallel(n_jobs=-1)(delayed(one)(df, s, h) for s in range(1, 6) for h in ("next", "3m"))
    t = pd.DataFrame(rows).pivot(index="seed", columns="horizon", values="rps")
    t.to_csv(ROOT / "results/tables/boosting_seeds.csv", float_format="%.5f")
    print(t.round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
