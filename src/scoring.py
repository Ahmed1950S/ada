"""Scores for class probabilities, and tests on score differences.

Written with Claude (Anthropic); see docs/ai_use.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


# ------------------------------------------------------------------ scores ---
def rps(P, y) -> np.ndarray:
    """Ranked probability score per forecast, divided by K-1. 0 is perfect."""
    P, y = np.asarray(P, float), np.asarray(y, int)
    k = P.shape[1]
    F = P.cumsum(1)[:, :-1]
    O = (y[:, None] <= np.arange(k - 1)).astype(float)
    return ((F - O) ** 2).sum(1) / (k - 1)


def log_score(P, y) -> np.ndarray:
    P = np.asarray(P, float)
    return -np.log(np.clip(P[np.arange(len(y)), y], 1e-12, None))


def brier(P, y) -> np.ndarray:
    P = np.asarray(P, float)
    return ((P - np.eye(P.shape[1])[y]) ** 2).sum(1)


def floor_probs(p, eps: float) -> np.ndarray:
    p = np.clip(np.asarray(p, float), eps, None)
    return p / p.sum(-1, keepdims=True)


# ------------------------------------------------------------------- tests ---
def overlap_lags(dates: pd.DatetimeIndex, months: int | None) -> int:
    """Largest number of later meetings inside one target window (reported
    next to the tests: it is how many forecasts share the same outcome)."""
    if months is None:
        return 0
    ends = dates + pd.DateOffset(months=months)
    inside = dates.searchsorted(ends, side="right") - np.arange(len(dates)) - 1
    return int(inside.max())


def ewc_t(d) -> tuple[float, float, int]:
    """t statistic for mean(d) = 0, robust to autocorrelation, two-sided p.

    Equal-weighted cosine (EWC) estimator with nu = 0.4 n^(2/3) terms and
    t(nu) critical values (Lazarus, Lewis, Stock and Watson 2018, JBES 36(4)).

    Why not Newey-West with horizon-1 lags, as first planned: in samples of
    our size it rejects a true null 10-20% of the time at a nominal 5%
    (scripts/08_dm_size.py). EWC stays at 5-8%.
    """
    d = np.asarray(d, float)
    n = len(d)
    nu = max(int(0.4 * n ** (2 / 3)), 1)
    grid = (np.arange(1, n + 1) - 0.5) / n
    basis = np.sqrt(2 / n) * np.cos(np.pi * np.outer(np.arange(1, nu + 1), grid))
    lrv = float(((basis @ (d - d.mean())) ** 2).mean())
    if n < 20 or lrv <= 1e-18:
        return np.nan, np.nan, nu
    t = float(d.mean() / np.sqrt(lrv / n))
    return t, float(2 * stats.t.sf(abs(t), nu)), nu


def diebold_mariano(loss_a, loss_b) -> dict:
    """H0: equal expected loss. A negative mean difference: a is better."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    t, p, nu = ewc_t(d)
    return {"mean_diff": float(d.mean()), "t": t, "p": p, "df": nu, "n": len(d)}


def clark_west(actual, f_small, f_big) -> dict:
    """Nested models, squared error. One-sided: H1 the bigger model is better."""
    y, a, b = (np.asarray(v, float) for v in (actual, f_small, f_big))
    d = (y - a) ** 2 - ((y - b) ** 2 - (a - b) ** 2)
    t, _, nu = ewc_t(d)
    return {"mean_diff": float(d.mean()), "t": t, "p": float(stats.t.sf(t, nu)), "df": nu, "n": len(y)}


def model_confidence_set(losses: pd.DataFrame, size: float, reps: int, block: int, seed: int) -> pd.Series:
    """MCS p-value per model (Hansen, Lunde and Nason 2011), from the `arch` package."""
    from arch.bootstrap import MCS

    m = MCS(losses, size=size, reps=reps, block_size=block, method="max", bootstrap="stationary", seed=seed)
    m.compute()
    return m.pvalues["Pvalue"].reindex(losses.columns)
