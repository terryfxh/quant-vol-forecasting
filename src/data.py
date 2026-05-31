"""
Data loading for the volatility study.

* ``yfinance``  -- daily log returns (in percent) of an index/ETF (default SPY).
  Use this on your own machine; it needs internet access.

* ``simulate``  -- returns drawn from a *known* GARCH(1,1) process. Because the
  data-generating process and its latent conditional variance are known exactly,
  this is the ideal controlled experiment: we can ask both "does our GARCH MLE
  recover the truth?" and "can flexible ML beat a correctly specified model on
  its own turf?". It is fully reproducible and needs no network.

Returns are in percent (log-return x 100) so the MLE is well scaled.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_garch(n=4000, omega=0.05, alpha=0.08, beta=0.90, seed=11):
    """
    Simulate GARCH(1,1) percent returns:
        h_t = omega + alpha * r_{t-1}^2 + beta * h_{t-1},   r_t = sqrt(h_t) * z_t.
    Returns (returns, true_variance) as pandas Series indexed by business days.
    The persistence alpha+beta (close to 1) controls how slowly volatility
    mean-reverts; higher persistence means longer volatility clustering.
    """
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    r = np.zeros(n)
    h = np.zeros(n)
    h[0] = omega / max(1e-8, 1 - alpha - beta)      # unconditional variance
    r[0] = np.sqrt(h[0]) * z[0]
    for t in range(1, n):
        h[t] = omega + alpha * r[t - 1] ** 2 + beta * h[t - 1]
        r[t] = np.sqrt(h[t]) * z[t]
    idx = pd.bdate_range("2008-01-02", periods=n)
    return (pd.Series(r, index=idx, name="ret"),
            pd.Series(h, index=idx, name="true_var"))


def load_yfinance(ticker="SPY", start="2008-01-01", end="2024-12-31"):
    """Daily log returns in percent for a single ticker."""
    import yfinance as yf
    raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if raw is None or len(raw) == 0:
        raise RuntimeError("yfinance returned no data.")
    px = raw["Close"]
    px = px.iloc[:, 0] if hasattr(px, "columns") else px
    ret = (np.log(px).diff().dropna() * 100.0)
    ret.name = "ret"
    return ret, None


def load_returns(source, ticker, start, end):
    """Return (returns, true_variance_or_None, source_used)."""
    if source == "simulate":
        r, hv = simulate_garch()
        return r, hv, "simulate"
    try:
        r, _ = load_yfinance(ticker, start, end)
        return r, None, "yfinance"
    except Exception as exc:
        print(f"[data] yfinance unavailable ({exc}); using simulated GARCH.")
        r, hv = simulate_garch()
        return r, hv, "simulate (fallback)"
