"""
Volatility models.

* EWMA (RiskMetrics): h_t = lambda*h_{t-1} + (1-lambda)*r_{t-1}^2, lambda=0.94.
  A one-parameter exponentially weighted variance, the industry baseline.

* GARCH(1,1), estimated by Gaussian maximum likelihood from scratch:

      h_t = omega + alpha * r_{t-1}^2 + beta * h_{t-1},   r_t | F_{t-1} ~ N(0, h_t).

  We minimize the negative log-likelihood with scipy, under the constraints
  omega > 0, alpha,beta >= 0, and stationarity alpha + beta < 1. Implementing
  the recursion and the likelihood directly (rather than calling a library) is
  the point: it shows the model is understood, not just imported.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


def ewma_variance(returns, lam=0.94):
    """One-step-ahead EWMA variance forecast h_t (aligned to predict r_t)."""
    r = returns.values
    h = np.empty(len(r))
    h[0] = np.var(r)
    for t in range(1, len(r)):
        h[t] = lam * h[t - 1] + (1 - lam) * r[t - 1] ** 2
    return h


@dataclass
class GarchFit:
    omega: float
    alpha: float
    beta: float
    loglik: float

    @property
    def persistence(self):
        return self.alpha + self.beta

    @property
    def uncond_var(self):
        return self.omega / max(1e-12, 1 - self.alpha - self.beta)


def _filter_variance(r, omega, alpha, beta, h0):
    h = np.empty(len(r))
    h[0] = h0
    for t in range(1, len(r)):
        h[t] = omega + alpha * r[t - 1] ** 2 + beta * h[t - 1]
    return h


def _neg_loglik(params, r, h0):
    omega, alpha, beta = params
    if omega <= 0 or alpha < 0 or beta < 0 or alpha + beta >= 0.99999:
        return 1e10
    h = _filter_variance(r, omega, alpha, beta, h0)
    h = np.maximum(h, 1e-12)
    ll = -0.5 * np.sum(np.log(2 * np.pi) + np.log(h) + r ** 2 / h)
    return -ll


def fit_garch(returns):
    """Fit GARCH(1,1) by MLE. Returns a GarchFit."""
    r = returns.values
    h0 = np.var(r)
    x0 = [0.1 * h0, 0.05, 0.90]
    bounds = [(1e-8, None), (0.0, 0.999), (0.0, 0.999)]
    res = minimize(_neg_loglik, x0, args=(r, h0), method="L-BFGS-B",
                   bounds=bounds, options={"maxiter": 500, "ftol": 1e-9})
    omega, alpha, beta = res.x
    return GarchFit(omega=float(omega), alpha=float(alpha),
                    beta=float(beta), loglik=float(-res.fun))


def garch_variance_path(returns, fit, h0=None):
    """
    Filtered one-step variance forecasts h_t for the full `returns` series using
    fixed parameters. For out-of-sample evaluation, fit on train then run this
    on the whole series and slice the test portion.
    """
    r = returns.values
    h0 = np.var(r) if h0 is None else h0
    return _filter_variance(r, fit.omega, fit.alpha, fit.beta, h0)
