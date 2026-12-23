"""Ordered probit / logit by penalised maximum likelihood.

    y* = x'b + u,   class k  if  c[k-1] < y* <= c[k]
    P(class k | x) = F(c[k] - x'b) - F(c[k-1] - x'b)

One class covers all linear models in the project:
  Taylor-type rules   probit, no penalty (a tiny ridge keeps the fit finite
                      when a few moves are perfectly separated)
  elastic net         logit, penalty lam * (alpha*|b|_1 + (1-alpha)/2*|b|_2^2)
  market rule         probit with symmetric cutpoints -c, +c

Regressors are standardised with training-window moments, so the penalty
treats them alike. The L1 term is made smooth by writing b = p - m with
p, m >= 0 (standard trick), which L-BFGS-B handles with simple bounds.

Written with Claude (Anthropic); see docs/ai_use.md.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, ndtr

RIDGE_MIN = 1e-4


def _cdf_pdf(z, link):
    if link == "probit":
        return ndtr(z), np.exp(-0.5 * np.clip(z, -38, 38) ** 2) / np.sqrt(2 * np.pi)
    f = expit(z)
    return f, f * (1 - f)


class OrderedModel:
    def __init__(self, k: int, link="probit", lam=0.0, alpha=0.0, symmetric=False):
        self.k, self.link, self.lam, self.alpha, self.symmetric = k, link, lam, alpha, symmetric
        if symmetric and k != 3:
            raise ValueError("symmetric cutpoints are defined for 3 classes")

    # -- cutpoints: c1 free, later ones c1 + sum(exp(gaps)); symmetric: -exp(g), +exp(g)
    def _cuts(self, a):
        if self.symmetric:
            c = np.exp(a[0])
            return np.array([-c, c]), np.array([[-c], [c]])
        gaps = np.exp(a[1:])
        cuts = a[0] + np.concatenate([[0.0], np.cumsum(gaps)])
        jac = np.zeros((len(cuts), len(a)))
        jac[:, 0] = 1.0
        for j in range(len(gaps)):
            jac[j + 1:, j + 1] = gaps[j]
        return cuts, jac

    def _loss(self, theta, X, y, n_a, l1, l2):
        n, d = X.shape
        a, p, m = theta[:n_a], theta[n_a:n_a + d], theta[n_a + d:]
        b = p - m
        cuts, jac = self._cuts(a)
        eta = X @ b
        edges = np.concatenate([[-np.inf], cuts, [np.inf]])
        Fu, fu = _cdf_pdf(edges[y + 1] - eta, self.link)
        Fl, fl = _cdf_pdf(edges[y] - eta, self.link)
        P = np.clip(Fu - Fl, 1e-12, None)
        loss = -np.log(P).mean() + l1 * (p + m).sum() + 0.5 * l2 * (b @ b)
        g_eta = (fu - fl) / P / n                      # d loss / d eta
        g_b = X.T @ g_eta + l2 * b
        g_c = np.zeros(len(cuts))
        up, lo = y < len(cuts), y > 0
        np.add.at(g_c, y[up], -(fu / P / n)[up])
        np.add.at(g_c, y[lo] - 1, (fl / P / n)[lo])
        return loss, np.concatenate([jac.T @ g_c, g_b + l1, -g_b + l1])

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, int)
        self.mean_, sd = X.mean(0), X.std(0)
        self.sd_ = np.where(sd > 1e-12, sd, 1.0)
        # the market rule has no intercept: a flat curve must mean "no move expected"
        Z = X / self.sd_ if self.symmetric else (X - self.mean_) / self.sd_
        # classes never seen in training cannot get a cutpoint: fit on the others
        self.seen_ = np.arange(self.k) if self.symmetric else np.unique(y)
        if len(self.seen_) == 1:
            self.cuts_ = None
            return self
        yy = y if self.symmetric else np.searchsorted(self.seen_, y)
        if self.symmetric:
            a0 = np.array([0.0])
        else:
            share = np.cumsum(np.bincount(yy, minlength=len(self.seen_)))[:-1] / len(yy)
            q = np.log(share / (1 - share)) * (0.6 if self.link == "probit" else 1.0)
            a0 = np.concatenate([[q[0]], np.log(np.maximum(np.diff(q), 1e-2))])
        n_a, d = len(a0), Z.shape[1]
        l1, l2 = self.lam * self.alpha, self.lam * (1 - self.alpha) + RIDGE_MIN
        start = np.concatenate([a0, np.full(2 * d, 1e-3)])
        bounds = [(-12, 12)] * n_a + [(0, None)] * (2 * d)
        r = minimize(self._loss, start, args=(Z, yy, n_a, l1, l2), jac=True, method="L-BFGS-B",
                     bounds=bounds, options={"maxiter": 1000, "ftol": 1e-10, "gtol": 1e-7})
        self.cuts_, _ = self._cuts(r.x[:n_a])
        self.beta_ = r.x[n_a:n_a + d] - r.x[n_a + d:]          # per standard deviation
        self.beta_raw_ = self.beta_ / self.sd_                 # per unit of x
        return self

    def predict_proba(self, X):
        X = np.asarray(X, float)
        out = np.zeros((len(X), self.k))
        if self.cuts_ is None:
            out[:, self.seen_[0]] = 1.0
            return out
        Z = X / self.sd_ if self.symmetric else (X - self.mean_) / self.sd_
        edges = np.concatenate([[-np.inf], self.cuts_, [np.inf]])
        F = _cdf_pdf(edges[None, :] - (Z @ self.beta_)[:, None], self.link)[0]
        out[:, self.seen_] = np.diff(F, axis=1)
        return out
