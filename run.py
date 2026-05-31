"""
GARCH(1,1) vs. machine learning for one-day-ahead volatility forecasting.

Pipeline
--------
1. Load daily returns (real via yfinance, or a reproducible GARCH simulation).
2. Split into train / test by date.
3. Fit, on the training window:
     - EWMA (RiskMetrics, lambda = 0.94)        -- baseline
     - GARCH(1,1) by maximum likelihood (own implementation)
     - Gradient-boosted trees on lagged realized-variance features
4. Produce one-step-ahead variance forecasts on the test window (no look-ahead)
   and score them with MSE and QLIKE against the realized proxy r^2. On
   simulated data we additionally score against the *true* latent variance.

    python run.py                       # simulated GARCH (default)
    python run.py --source yfinance --ticker SPY
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import load_returns
from src.garch import ewma_variance, fit_garch, garch_variance_path
from src.features import build_dataset
from src.ml import fit_predict_gbt
from src.evaluate import mse, qlike

RESULTS = Path(__file__).parent / "results"
INK, ACCENT, BLUE, RED, GREY = "#16140f", "#15543a", "#1d4e89", "#9b2226", "#9b958a"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["simulate", "yfinance"], default="simulate")
    p.add_argument("--ticker", default="SPY")
    p.add_argument("--start", default="2008-01-01")
    p.add_argument("--end", default="2024-12-31")
    p.add_argument("--train-frac", type=float, default=0.6)
    return p.parse_args()


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, alpha=0.25, lw=0.6)
    ax.tick_params(labelsize=9)


def main():
    args = parse_args()
    RESULTS.mkdir(exist_ok=True)
    ret, true_var, source = load_returns(args.source, args.ticker, args.start, args.end)
    n = len(ret)
    split = int(n * args.train_frac)
    print(f"[info] source={source}  obs={n}  train={split}  test={n-split}")

    # realized proxy and (if simulated) the latent truth, on the test window
    proxy = (ret ** 2)
    test_idx = ret.index[split:]
    proxy_test = proxy.loc[test_idx].values

    # --- EWMA -------------------------------------------------------------
    ew = pd.Series(ewma_variance(ret, lam=0.94), index=ret.index)
    ew_test = ew.loc[test_idx].values

    # --- GARCH(1,1): fit on train, filter forward -------------------------
    fit = fit_garch(ret.iloc[:split])
    garch_path = pd.Series(garch_variance_path(ret, fit), index=ret.index)
    garch_test = garch_path.loc[test_idx].values
    print(f"[garch] omega={fit.omega:.4f} alpha={fit.alpha:.4f} beta={fit.beta:.4f} "
          f"persistence={fit.persistence:.4f}")

    # --- ML: gradient-boosted trees ---------------------------------------
    X, y = build_dataset(ret)
    Xtr, ytr = X.loc[X.index < test_idx[0]], y.loc[y.index < test_idx[0]]
    Xte = X.loc[X.index >= test_idx[0]]
    ml_pred, _ = fit_predict_gbt(Xtr, ytr, Xte)
    ml_test = pd.Series(ml_pred, index=Xte.index)
    # align all models to the common test index actually covered by features
    common = test_idx.intersection(Xte.index)
    cm = {i: k for k, i in enumerate(test_idx)}
    sel = np.array([cm[i] for i in common])
    proxy_c = proxy.loc[common].values
    forecasts = {
        "EWMA(0.94)": ew.loc[common].values,
        "GARCH(1,1)": garch_path.loc[common].values,
        "GBT (ML)": ml_test.loc[common].values,
    }

    # --- scoring ----------------------------------------------------------
    scores = {}
    for name, h in forecasts.items():
        row = {"MSE_vs_proxy": round(mse(proxy_c, h), 4),
               "QLIKE_vs_proxy": round(qlike(proxy_c, h), 5)}
        if true_var is not None:
            tv = true_var.loc[common].values
            row["MSE_vs_true"] = round(mse(tv, h), 4)
            row["QLIKE_vs_true"] = round(qlike(tv, h), 5)
        scores[name] = row
        print(f"[score] {name:12s} {row}")

    out = {
        "source": source, "ticker": args.ticker if source != "simulate" else "SIM",
        "n_obs": n, "train": split, "test": int(len(common)),
        "garch_fit": {"omega": round(fit.omega, 5), "alpha": round(fit.alpha, 5),
                      "beta": round(fit.beta, 5),
                      "persistence": round(fit.persistence, 5),
                      "loglik": round(fit.loglik, 2)},
        "scores": scores,
    }
    if source.startswith("simulate"):
        out["true_params"] = {"omega": 0.05, "alpha": 0.08, "beta": 0.90,
                              "persistence": 0.98}
    (RESULTS / "results.json").write_text(json.dumps(out, indent=2))

    _plot_paths(common, forecasts, proxy_c, true_var)
    _plot_scores(scores, true_var is not None)
    print(f"[done] wrote results + figures to {RESULTS}")


def _plot_paths(idx, forecasts, proxy, true_var):
    fig, ax = plt.subplots(figsize=(9.4, 4.4))
    sl = slice(0, min(300, len(idx)))
    x = idx[sl]
    ax.plot(x, np.sqrt(proxy[sl]), color=GREY, lw=0.8, alpha=0.7, label="|return| (proxy)")
    if true_var is not None:
        ax.plot(x, np.sqrt(true_var.loc[idx].values[sl]), color=INK, lw=1.6, label="true vol")
    ax.plot(x, np.sqrt(forecasts["GARCH(1,1)"][sl]), color=ACCENT, lw=1.3, label="GARCH(1,1)")
    ax.plot(x, np.sqrt(forecasts["EWMA(0.94)"][sl]), color=BLUE, lw=1.0, label="EWMA")
    ax.plot(x, np.sqrt(forecasts["GBT (ML)"][sl]), color=RED, lw=1.0, label="GBT (ML)")
    ax.set_ylabel("forecast volatility (%/day)", fontsize=10)
    ax.set_title("One-day-ahead volatility forecasts (test window)", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, ncol=3)
    style(ax)
    fig.tight_layout(); fig.savefig(RESULTS / "01_forecasts.png", dpi=130); plt.close(fig)


def _plot_scores(scores, has_true):
    key = "QLIKE_vs_true" if has_true else "QLIKE_vs_proxy"
    names = list(scores)
    vals = [scores[n][key] for n in names]
    colors = [ACCENT if n == "GARCH(1,1)" else INK if "EWMA" in n else RED for n in names]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    ax.bar(names, vals, color=colors, width=0.6)
    ax.set_ylabel(key.replace("_", " "), fontsize=10)
    ax.set_title("Out-of-sample QLIKE (lower is better)", fontsize=11, color=INK)
    style(ax)
    fig.tight_layout(); fig.savefig(RESULTS / "02_scores.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
