"""Forecast-evaluation losses for volatility models.

Volatility is latent, so forecasts are scored against a noisy proxy (the
realized variance r^2). MSE and QLIKE are the two losses that Patton (2011)
showed remain consistent under such a noisy proxy -- i.e. they rank models
correctly on average despite the noise.

    MSE   = mean( (proxy - h)^2 )
    QLIKE = mean( proxy/h - log(proxy/h) - 1 )   >= 0, min at h = proxy
"""
from __future__ import annotations

import numpy as np


def mse(proxy, h):
    proxy, h = np.asarray(proxy), np.asarray(h)
    return float(np.mean((proxy - h) ** 2))


def qlike(proxy, h):
    proxy, h = np.asarray(proxy), np.maximum(np.asarray(h), 1e-12)
    ratio = np.maximum(proxy, 1e-12) / h
    return float(np.mean(ratio - np.log(ratio) - 1.0))
