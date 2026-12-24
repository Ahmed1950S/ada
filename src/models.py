"""The models of the race. Every model maps a training window to class
probabilities for one meeting, through the same interface:

    model.fit(train, y, end, retune)      train: DataFrame, y: class index,
    model.predict(row) -> K probabilities end: day each target became known

Written with Claude (Anthropic); see docs/ai_use.md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

from . import config as C
from .ordered import OrderedModel
from .scoring import floor_probs, rps


class Frequency:
    """Rule 1: class frequencies in the training window."""

    def __init__(self, k):
        self.k = k

    def fit(self, train, y, end, retune):
        self.p = np.bincount(y, minlength=self.k) / len(y)

    def predict(self, row):
        return self.p


class OrderedRule:
    """Rules 2-6: ordered probit on a few pre-specified variables. Training
    rows with a missing variable are dropped; a missing value on the forecast
    day gives no forecast (NaN), never an imputed one."""

    def __init__(self, k, cols, symmetric=False):
        self.k, self.cols, self.symmetric = k, cols, symmetric

    def fit(self, train, y, end, retune):
        ok = train[self.cols].notna().all(axis=1).to_numpy()
        self.m = OrderedModel(self.k, "probit", symmetric=self.symmetric) if ok.sum() >= 20 else None
        if self.m:
            self.m.fit(train.loc[ok, self.cols], y[ok])

    def predict(self, row):
        x = row[self.cols].to_numpy(float)
        if self.m is None or np.isnan(x).any():
            return np.full(self.k, np.nan)
        return self.m.predict_proba(x[None])[0]


class TunedML:
    """Elastic-net ordered logit, random forest or gradient boosting, tuned on
    expanding validation blocks inside the training window by mean RPS."""

    def __init__(self, k, cols, kind):
        self.k, self.cols, self.kind = k, cols, kind
        self.grid = {"enet": C.GRID_ENET, "rf": C.GRID_RF, "gb": C.GRID_GB}[kind]
        self.best = None

    def _make(self, g):
        if self.kind == "enet":
            return OrderedModel(self.k, "logit", **g)
        if self.kind == "rf":
            return RandomForestClassifier(n_estimators=C.RF_TREES, random_state=C.SEED, n_jobs=1, **g)
        return GradientBoostingClassifier(random_state=C.SEED, **C.GB_FIXED, **g)

    def _fit_one(self, X, y, g):
        med = np.nanmedian(np.where(np.isnan(X).all(0), 0.0, X), axis=0)  # training medians only
        X = np.where(np.isnan(X), med, X)
        if len(np.unique(y)) == 1:
            return med, None, y[0]
        return med, self._make(g).fit(X, y), None

    def _proba(self, fitted, X):
        med, m, only = fitted
        out = np.zeros((len(X), self.k))
        if m is None:
            out[:, only] = 1.0
        elif self.kind == "enet":
            out = m.predict_proba(np.where(np.isnan(X), med, X))
        else:
            out[:, m.classes_] = m.predict_proba(np.where(np.isnan(X), med, X))
        return floor_probs(out, C.PROB_FLOOR)

    def _tune(self, X, y, days, end):
        n = len(y)
        blocks = np.array_split(np.arange(int(np.ceil(C.CV_MIN_TRAIN * n)), n), C.CV_BLOCKS)
        score = np.zeros(len(self.grid))
        for val in blocks:
            tr = np.flatnonzero(end < days[val[0]])        # same purge as the outer loop
            if len(tr) < 15:
                continue
            for i, g in enumerate(self.grid):
                score[i] += rps(self._proba(self._fit_one(X[tr], y[tr], g), X[val]), y[val]).sum()
        return self.grid[int(np.argmin(score))]

    def fit(self, train, y, end, retune):
        X = train[self.cols].to_numpy(float)
        if retune or self.best is None:
            self.best = self._tune(X, y, train.index.to_numpy(), np.asarray(end, "datetime64[ns]"))
        self.fitted = self._fit_one(X, y, self.best)

    def predict(self, row):
        return self._proba(self.fitted, row[self.cols].to_numpy(float)[None])[0]


def build(name: str, k: int, horizon: str, features: list[str]):
    """Model by name. Returns None when it is not defined for this horizon."""
    if name == "r1_frequency":
        return Frequency(k)
    if name == "r2_classic_taylor":
        return OrderedRule(k, ["taylor_gap"])
    if name == "r3_estimated_taylor":
        return OrderedRule(k, C.TAYLOR)
    if name == "r4_projection_taylor":
        return OrderedRule(k, C.PROJECTION)
    if name == "r5_threshold_taylor":
        return OrderedRule(k, C.PROJECTION + ["proj_hicp_above"])
    if name == "r6_market":
        return OrderedRule(k, [f"mkt_{horizon}"], symmetric=(k == 3))
    if name == "r6b_euribor":
        return OrderedRule(k, [f"eur_{horizon}"], symmetric=(k == 3)) if horizon != "12m" else None
    if name == "r6c_market_level":     # post hoc, see dataset.market_level_signals
        return OrderedRule(k, [f"mktl_{horizon}"], symmetric=(k == 3))
    if name == "r6d_euribor_level":    # post hoc, licensed.euribor_level_signals
        return OrderedRule(k, [f"eurl_{horizon}"], symmetric=(k == 3)) if horizon != "12m" else None
    if name.startswith("ml_"):
        return TunedML(k, features, name[3:])
    raise ValueError(name)


MODELS = ["r1_frequency", "r2_classic_taylor", "r3_estimated_taylor", "r4_projection_taylor",
          "r5_threshold_taylor", "r6_market", "r6b_euribor", "ml_enet", "ml_rf", "ml_gb"]
NEEDS_PROJECTIONS = {"r4_projection_taylor", "r5_threshold_taylor", "ml_enet", "ml_rf", "ml_gb"}
