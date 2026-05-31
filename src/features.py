"""
Feature engineering for the machine-learning forecaster.

The target is next-day realized variance, proxied by r_{t+1}^2. Features use
only information available at the close of day t (lagged returns and rolling
realized-variance windows), so there is no look-ahead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_dataset(returns):
    """
    Return (X, y) where X is a feature DataFrame and y = r_{t+1}^2 (next-day
    realized variance proxy), aligned and with NaNs dropped.
    """
    r = returns.rename("ret")
    df = pd.DataFrame({"ret": r})
    r2 = r ** 2

    # lagged squared returns (ARCH-style memory)
    for k in (1, 2, 3, 5):
        df[f"r2_lag{k}"] = r2.shift(k)
    # rolling realized variance over several windows
    for w in (5, 10, 22, 66):
        df[f"rv_{w}"] = r2.rolling(w).mean()
    # rolling mean absolute return and recent signed return (leverage proxy)
    df["abs_5"] = r.abs().rolling(5).mean()
    df["ret_lag1"] = r.shift(1)
    # EWMA variance feature
    ew = r2.ewm(alpha=1 - 0.94).mean()
    df["ewma"] = ew.shift(1)

    df["target"] = r2.shift(-1)        # next-day realized variance proxy
    df = df.drop(columns=["ret"]).dropna()
    y = df.pop("target")
    return df, y
