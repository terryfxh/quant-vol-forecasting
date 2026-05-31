"""Gradient-boosted-tree volatility forecaster."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor


def fit_predict_gbt(X_train, y_train, X_test, seed=0):
    """
    Train gradient-boosted trees to predict next-day realized variance.
    We learn in log-space (log(1+y)) so predictions stay positive and the loss
    is less dominated by a few huge squared returns; predictions are mapped back.
    """
    model = HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.05, max_iter=400,
        l2_regularization=1.0, random_state=seed,
    )
    model.fit(X_train.values, np.log1p(y_train.values))
    pred = np.expm1(model.predict(X_test.values))
    return np.maximum(pred, 1e-8), model
