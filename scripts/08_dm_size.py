"""Size of the Diebold-Mariano test in samples like ours (no project data).

Loss differences are simulated under the null (equal accuracy) with the
overlap of an h-month target (moving average) and some extra persistence.
A 5% test should reject about 5% of the time.

Usage: python scripts/08_dm_size.py     -> results/tables/dm_size.csv

Written with Claude (Anthropic); see docs/ai_use.md.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.scoring import ewc_t  # noqa: E402

N, REPS = 190, 4000


def newey_west_p(d, lags: int) -> float:
    """Bartlett kernel, `lags` lags, Harvey-Leybourne-Newbold factor, t(n-1)."""
    n, h, e = len(d), lags + 1, d - d.mean()
    v = e @ e / n + sum(2 * (1 - j / h) * (e[j:] @ e[:-j]) / n for j in range(1, h))
    adj = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return 2 * stats.t.sf(abs(adj * d.mean() / np.sqrt(v / n)), n - 1)


def main() -> int:
    rng = np.random.default_rng(1)
    rows = []
    for lags in (0, 3, 6, 12):
        for rho in (0.0, 0.4):
            nw = ewc = 0
            for _ in range(REPS):
                u = rng.standard_normal(N + lags + 50)
                for i in range(1, len(u)):
                    u[i] += rho * u[i - 1]
                d = np.convolve(u[50:], np.ones(lags + 1), "valid")[:N]
                nw += newey_west_p(d, lags) < 0.05
                ewc += ewc_t(d)[1] < 0.05
            rows.append({"overlap": lags, "persistence": rho, "newey_west": nw / REPS, "ewc": ewc / REPS})
    out = ROOT / "results" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame(rows)
    t.to_csv(out / "dm_size.csv", index=False)
    print("Rejection rate of a true null at the 5% level\n" + t.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
