"""Svensson (1994) yield-curve functions, in the ECB's parameterisation.

The ECB publishes daily Svensson parameters (BETA0..BETA3, TAU1, TAU2) for
its AAA and all-issuer curves. Rates are in percent, continuously
compounded; maturities m are in years. Having the parameters means you can
compute the forward rate for ANY window (e.g. exactly one month ahead, or up
to the next meeting) instead of being limited to the published grid.

    spot(m)  = b0 + b1*L1 + b2*(L1 - e1) + b3*(L2 - e2)
    fwd_i(m) = b0 + b1*e1 + b2*(m/t1)*e1 + b3*(m/t2)*e2
    with Lk = (1 - exp(-m/tk)) / (m/tk),  ek = exp(-m/tk)

Forward between m1 and m2 (continuously compounded):
    f(m1, m2) = (spot(m2)*m2 - spot(m1)*m1) / (m2 - m1)
"""
from __future__ import annotations

import numpy as np


def _loading(m: np.ndarray, tau) -> np.ndarray:
    x = np.asarray(m, dtype=float) / tau
    # -expm1(-x) = 1 - exp(-x) without cancellation error for small x,
    # which matters for very short maturities (one meeting ahead ~ 0.1y).
    with np.errstate(divide="ignore", invalid="ignore"):
        out = -np.expm1(-x) / x
    return np.where(x == 0, 1.0, out)  # limit as m -> 0


def spot(m, b0, b1, b2, b3, t1, t2):
    m = np.asarray(m, dtype=float)
    l1, l2 = _loading(m, t1), _loading(m, t2)
    return b0 + b1 * l1 + b2 * (l1 - np.exp(-m / t1)) + b3 * (l2 - np.exp(-m / t2))


def inst_forward(m, b0, b1, b2, b3, t1, t2):
    m = np.asarray(m, dtype=float)
    e1, e2 = np.exp(-m / t1), np.exp(-m / t2)
    return b0 + b1 * e1 + b2 * (m / t1) * e1 + b3 * (m / t2) * e2


def forward(m1, m2, b0, b1, b2, b3, t1, t2):
    """Continuously compounded forward rate between maturities m1 < m2 (years)."""
    m1 = np.asarray(m1, dtype=float)
    m2 = np.asarray(m2, dtype=float)
    z1 = spot(m1, b0, b1, b2, b3, t1, t2)
    z2 = spot(m2, b0, b1, b2, b3, t1, t2)
    return (z2 * m2 - z1 * m1) / (m2 - m1)
