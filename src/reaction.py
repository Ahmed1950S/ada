"""Part C tools: how does the ECB respond? (Not: how well can we forecast?)

  lr_break          likelihood-ratio test for a break in an ordered probit,
                    with a parametric bootstrap instead of chi-square values
  inertial_taylor   OLS partial-adjustment rule, for the Taylor principle
  ale_1d            accumulated local effects of one variable
  group_shapley     exact Shapley values for groups of variables

Written with Claude (Anthropic); see docs/ai_use.md.
"""
from __future__ import annotations

from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd

from .ordered import OrderedModel


# ------------------------------------------------------------- break tests ---
def loglik(X, y, k: int) -> float:
    P = OrderedModel(k, "probit").fit(X, y).predict_proba(X)
    return float(np.log(np.clip(P[np.arange(len(y)), y], 1e-12, None)).sum())


def lr_break(X, y, first_after: int, k: int, reps: int, seed: int) -> dict:
    """H0: one ordered probit for the whole sample. H1: separate slopes AND
    cutpoints before and after. Chi-square critical values are unreliable with
    a handful of moves per side, so p comes from data simulated under H0."""
    X, y = np.asarray(X, float), np.asarray(y, int)

    def stat(yy):
        return 2 * (loglik(X[:first_after], yy[:first_after], k) + loglik(X[first_after:], yy[first_after:], k)
                    - loglik(X, yy, k))

    lr = stat(y)
    P = OrderedModel(k, "probit").fit(X, y).predict_proba(X)
    rng = np.random.default_rng(seed)
    F = P.cumsum(1)
    sims = [stat((rng.random(len(y))[:, None] > F).sum(1).clip(max=k - 1)) for _ in range(reps)]
    return {"lr": lr, "p_boot": (1 + int(np.sum(np.array(sims) >= lr))) / (reps + 1),
            "n_before": first_after, "n_after": len(y) - first_after}


# -------------------------------------------------------- Taylor principle ---
def ols(X, y):
    XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ y
    return b, y - X @ b, XtX


def inertial_taylor(rate, lagged, inflation, slack, lags: int) -> dict:
    """i_t = a + rho i_{t-1} + b_pi pi_t + b_x x_t + e.   Long-run response of
    the rate to inflation: b_pi / (1 - rho), standard error by the delta method
    from a Newey-West covariance matrix. Taylor principle: long-run > 1."""
    y = np.asarray(rate, float)
    X = np.column_stack([np.ones(len(y)), lagged, inflation, slack]).astype(float)
    b, e, XtX = ols(X, y)
    Z = X * e[:, None]
    S = Z.T @ Z
    for j in range(1, lags + 1):
        G = Z[j:].T @ Z[:-j]
        S += (1 - j / (lags + 1)) * (G + G.T)
    V = XtX @ S @ XtX
    lr = b[2] / (1 - b[1])
    g = np.array([0, b[2] / (1 - b[1]) ** 2, 1 / (1 - b[1]), 0])
    return {"rho": b[1], "short_run": b[2], "se_short_run": np.sqrt(V[2, 2]), "long_run": lr,
            "se_long_run": float(np.sqrt(g @ V @ g)), "slack": b[3], "n": len(y)}


# --------------------------------------------------------------------- ALE ---
def ale_1d(predict, X: np.ndarray, j: int, edges: np.ndarray) -> np.ndarray:
    """Accumulated local effects at the bin edges, centred to mean zero.
    Inside a bin only x_j moves, and only for the rows that are really there:
    no extrapolation to impossible combinations, unlike partial dependence."""
    x = X[:, j]
    b = np.clip(np.searchsorted(edges, x, side="left") - 1, 0, len(edges) - 2)
    lo, hi = X.copy(), X.copy()
    lo[:, j], hi[:, j] = edges[b], edges[b + 1]
    diff = predict(hi) - predict(lo)
    count = np.bincount(b, minlength=len(edges) - 1)
    step = np.bincount(b, weights=diff, minlength=len(edges) - 1) / np.maximum(count, 1)
    curve = np.concatenate([[0.0], step.cumsum()])
    mid = (curve[:-1] + curve[1:]) / 2
    return curve - (mid * count).sum() / count.sum()


def block_sample(n: int, block: int, rng) -> np.ndarray:
    """Moving-block bootstrap row numbers (keeps the serial dependence)."""
    starts = rng.integers(0, n - block + 1, int(np.ceil(n / block)))
    return (starts[:, None] + np.arange(block)).ravel()[:n]


# ----------------------------------------------------------------- Shapley ---
def group_shapley(predict, x: np.ndarray, background: np.ndarray, groups: list[list[int]]) -> tuple[np.ndarray, float]:
    """Exact Shapley values of variable groups for one row x.

    v(S) = mean prediction when the groups in S take their value from x and
    the others from the background rows. With 7 groups there are 128 subsets,
    so no approximation is needed. Values add up to predict(x) - mean(background).
    """
    G, n = len(groups), len(background)
    subsets = [s for r in range(G + 1) for s in combinations(range(G), r)]
    big = np.repeat(background[None], len(subsets), axis=0)
    for i, s in enumerate(subsets):
        for g in s:
            big[i][:, groups[g]] = x[groups[g]]
    v = predict(big.reshape(-1, background.shape[1])).reshape(len(subsets), n).mean(1)
    value = dict(zip(subsets, v))
    phi = np.zeros(G)
    for g in range(G):
        for s in subsets:
            if g not in s:
                w = factorial(len(s)) * factorial(G - len(s) - 1) / factorial(G)
                phi[g] += w * (value[tuple(sorted(s + (g,)))] - value[s])
    return phi, float(value[()])


# ------------------------------------------------- number of events in a year ---
def event_count(p) -> np.ndarray:
    """Poisson-binomial distribution: P(0, 1, ..., n events) when event i has
    probability p[i] and events are independent."""
    d = np.array([1.0])
    for q in np.asarray(p, float):
        d = np.convolve(d, [1 - q, q])
    return d
