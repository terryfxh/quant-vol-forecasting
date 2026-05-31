# Volatility Forecasting — GARCH vs. Machine Learning

A controlled comparison of one-day-ahead volatility forecasts from a classical
**GARCH(1,1)** model (implemented from scratch by maximum likelihood), the
industry-standard **EWMA / RiskMetrics** baseline, and a **gradient-boosted-tree**
machine-learning model. The guiding question:

> When volatility genuinely follows a GARCH process, can a flexible ML model beat
> a correctly specified parametric one — and how much can we even tell, given
> that volatility is never directly observed?

The headline study runs on **simulated data with a known GARCH(1,1)
data-generating process**. That is a deliberate choice: because the true latent
variance is known, we can (a) check that the hand-written MLE recovers the true
parameters, and (b) score every model against the *truth*, not just a noisy
proxy. The same code runs on real market data with one flag (see *Reproduce*).

---

## The models & the mathematics

**EWMA (RiskMetrics).** A one-parameter exponentially weighted variance,
$h_t = \lambda h_{t-1} + (1-\lambda) r_{t-1}^2$ with $\lambda = 0.94$. No fitting;
a strong, hard-to-beat baseline.

**GARCH(1,1), by maximum likelihood.** The conditional variance follows

$$h_t = \omega + \alpha\,r_{t-1}^2 + \beta\,h_{t-1},\qquad
r_t \mid \mathcal{F}_{t-1} \sim \mathcal{N}(0, h_t),$$

and the parameters are estimated by minimizing the Gaussian negative
log-likelihood, subject to $\omega>0$, $\alpha,\beta\ge 0$, and stationarity
$\alpha+\beta<1$. The recursion and likelihood are implemented directly (SciPy
only for the optimizer) — the point is to show the model is understood, not
imported. The persistence $\alpha+\beta$ governs how slowly volatility
mean-reverts; values near 1 produce the long volatility clustering seen in
markets.

**Gradient-boosted trees.** A `HistGradientBoostingRegressor` trained on lagged
realized-variance features (lagged $r^2$, rolling realized variance over 5/10/22/66
days, mean absolute return, an EWMA feature). It learns in log-space so forecasts
stay positive. Target: next-day $r_{t+1}^2$.

**Evaluation.** Volatility is latent, so forecasts are scored against the noisy
proxy $r^2$ using the two losses (Patton, 2011) that remain *consistent* under
such a proxy:

$$\text{MSE} = \overline{(r^2 - h)^2},\qquad
\text{QLIKE} = \overline{\tfrac{r^2}{h} - \log\tfrac{r^2}{h} - 1}.$$

On simulated data we additionally score against the **true** variance.

---

## Results (simulated GARCH, true $\alpha{=}0.08,\ \beta{=}0.90$)

**1 · The hand-written MLE recovers the truth.** Fitting on the 2,400-observation
training window:

| Parameter | True | Estimated |
|---|---|---|
| $\alpha$ | 0.080 | 0.089 |
| $\beta$ | 0.900 | 0.884 |
| persistence $\alpha+\beta$ | 0.980 | 0.973 |

**2 · Scored against the true latent variance (out-of-sample, 1,599 days),
GARCH wins decisively** — as it should, being the true model. Flexible ML does
*not* help here; it slightly overfits the noise.

| Model | MSE vs. truth | QLIKE vs. truth |
|---|---|---|
| **GARCH(1,1)** | **0.009** | **0.0005** |
| EWMA(0.94) | 0.150 | 0.0115 |
| GBT (ML) | 1.922 | 0.243 |

![Out-of-sample QLIKE](results/02_scores.png)

**3 · The methodological punchline.** Scored against the *realized proxy* $r^2$
instead of the truth, the three models look nearly identical (QLIKE 1.330 /
1.337 / 1.368). The proxy — a single squared draw — is so noisy that it almost
cannot tell apart models that differ by **orders of magnitude** against the
truth. This is the central lesson of volatility evaluation: with a noisy proxy
you need consistent loss functions *and* long samples (or a better realized-
variance proxy from intraday data) to rank models at all.

![Forecast paths](results/01_forecasts.png)

GARCH and EWMA track the true volatility closely; the ML forecast is noisier and
lags at turning points.

---

## What this demonstrates

- A **from-scratch GARCH MLE** — likelihood, constrained optimization, parameter
  recovery — not a black-box library call.
- Correct **forecast evaluation** of a latent quantity: consistent loss
  functions, an honest separation of "true" vs "proxy" scoring, strict
  out-of-sample discipline with no look-ahead.
- The maturity to report a result that **cuts against the ML hype**: when the
  parametric model is well specified, more flexibility is not better. ML earns
  its place on messier, higher-frequency, multi-feature problems — not on this one.

## Limitations & next steps

- The controlled experiment favours GARCH by construction (the data *is* GARCH).
  The honest real-data question is whether GARCH's edge over ML persists on
  actual index returns, where neither model is "true" — run `--source yfinance`
  to test it. On daily index volatility GARCH is famously hard to beat, but the
  margins narrow and asymmetry (leverage effect) starts to matter.
- Gaussian innovations only; real returns are fat-tailed (Student-$t$ GARCH) and
  asymmetric (GJR-GARCH / EGARCH) — natural extensions.
- A better volatility proxy (realized variance from intraday data) would sharpen
  the proxy-based evaluation considerably.

---

## Reproduce

```bash
pip install -r requirements.txt

# controlled simulated-GARCH study reported above (default, no internet)
python run.py

# real market data on your own machine
python run.py --source yfinance --ticker SPY --start 2008-01-01 --end 2024-12-31
```

Outputs land in `results/`: `results.json` plus the two figures above.

## Repository layout

```
quant-vol-forecasting/
├── run.py                 # pipeline: fit, forecast, score, plot
├── requirements.txt
├── src/
│   ├── data.py            # yfinance returns + reproducible GARCH simulation
│   ├── garch.py           # EWMA + GARCH(1,1) MLE (own implementation)
│   ├── features.py        # lagged realized-variance features for ML
│   ├── ml.py              # gradient-boosted-tree forecaster
│   └── evaluate.py        # MSE & QLIKE (proxy-consistent losses)
└── results/               # generated figures + results.json
```

---

*Built with Python (NumPy, pandas, SciPy, scikit-learn, matplotlib). The emphasis
is a correct, self-validating workflow — parameter recovery, proxy-aware
evaluation, and an honest, slightly contrarian conclusion about where machine
learning does and does not add value.*
