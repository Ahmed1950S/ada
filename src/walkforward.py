"""Expanding-window walk-forward with a purge.

At a meeting on day d, a past meeting may be used for training only if its
target was fully known BEFORE d. For the 12-month horizon this drops the last
year of meetings, whose outcomes overlap with the forecast window.

Written with Claude (Anthropic); see docs/ai_use.md.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import config as C
from . import models
from .dataset import to_class
from .scoring import floor_probs


def training_rows(end: np.ndarray, known: np.ndarray, day) -> np.ndarray:
    return np.flatnonzero(known & (end < np.datetime64(day)))


def run_one(df: pd.DataFrame, model_name: str, horizon: str, k: int, features: list[str],
            placebo: bool = False) -> pd.DataFrame:
    """All out-of-sample forecasts of one model at one horizon."""
    model = models.build(model_name, k, horizon, features)
    if model is None:
        return pd.DataFrame()
    delta = df[f"delta_{horizon}"].to_numpy(float)
    y = to_class(delta, k)
    end = df[f"end_{horizon}"].to_numpy("datetime64[ns]")
    todo = np.flatnonzero(df.index >= C.FIRST_FORECAST)
    if placebo:   # same features, wrong meetings
        rng = np.random.default_rng(C.SEED)
        df = df.copy()
        df[features] = df[features].to_numpy()[rng.permutation(len(df))]
    rows = []
    for step, i in enumerate(todo):
        tr = training_rows(end, y >= 0, df.index[i])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            model.fit(df.iloc[tr], y[tr], end[tr], retune=step % C.RETUNE_EVERY == 0)
            p = model.predict(df.iloc[i])
        p = floor_probs(p, C.PROB_FLOOR) if np.isfinite(p).all() else p
        # expected change = class means of the training window, weighted by p
        means = np.array([delta[tr][y[tr] == c].mean() if (y[tr] == c).any() else C.CLASS_FALLBACK[k][c]
                          for c in range(k)])
        rows.append({"decision_date": df.index[i], "horizon": horizon, "model": model_name,
                     **{f"p{c}": p[c] for c in range(k)}, "exp_change": float(p @ means),
                     "y": int(y[i]), "delta": delta[i], "n_train": len(tr),
                     "params": str(getattr(model, "best", None) or "")})
    return pd.DataFrame(rows)
