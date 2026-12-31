# Validation results

Planning date T0 = 2018-04-24. History: 13,318 posts. Later posts scored: 2,711 from 363 creators (80% of all later posts; the rest come from creators with fewer than 3 earlier posts).

Views, likes and comments are snapshot values recorded at trending time (Kaggle metadata). No follower counts exist in this dataset.

## 1 and 2. Temporal test and baselines

| Method | Posts | MAE (views) | Median APE | MAPE | Log MAE |
|---|---|---|---|---|---|
| SpendRight LightGBM P50 | 2711 | 277,056 | 39.6% | 76.8% | 0.547 |
| (a) Creator rolling average (last 5) | 2711 | 324,980 | 41.4% | 111.4% | 0.596 |
| (b) Heuristic proxy: median x trend rule (NOT a language model) | 2711 | 282,150 | 40.2% | 66.6% | 0.581 |
| Extra: creator median | 2711 | 284,087 | 40.3% | 65.2% | 0.582 |
| (b) Language-model guess | 0 | nan | nan% | nan% | nan |

| Against | Log-error difference (model minus baseline) | 95% CI | Reading |
|---|---|---|---|
| (a) Creator rolling average (last 5) | -0.050 | [-0.077, -0.023] | model better |
| (b) Heuristic proxy: median x trend rule (NOT a language model) | -0.034 | [-0.059, -0.010] | model better |
| Extra: creator median | -0.035 | [-0.060, -0.011] | model better |
| (b) Language-model guess | +nan | [+nan, +nan] | no clear difference |

## 3. Calibration of the 80% range

| Slice | Posts | Inside P10-P90 | Target |
|---|---|---|---|
| All later posts | 2711 | 80.2% | 80% |
| 3-4 posts | 176 | 76.7% | 80% |
| 5-9 | 370 | 83.8% | 80% |
| 10-29 | 831 | 81.8% | 80% |
| 30+ | 1334 | 78.7% | 80% |
| Days 0-13 | 839 | 82.4% | 80% |
| Days 14-27 | 723 | 79.8% | 80% |
| Days 28-41 | 701 | 79.9% | 80% |
| Days 42+ | 448 | 77.5% | 80% |

Below P10: 11.3% (ideal 10%). Below P50: 53.8% (ideal 50%). Above P90: 8.5% (ideal 10%). Median P90/P10 width: 5.4x.

## 4. ₹10,00,000 backtest

| Portfolio | Actual later views | Spend | Views per ₹1 lakh | Median-post basis | Biggest creator share | Creators | No later post | Per ₹1 lakh, posting creators only | Brand fit |
|---|---|---|---|---|---|---|---|---|---|
| SpendRight AI (as shipped) | 8.84M | ₹9,99,900 | 884K | 7.96M | 20% | 10 | 0 | 884K | 0.61 |
| SpendRight model only (no brand fit or rules) | 7.59M | ₹9,99,700 | 759K | 5.65M | 37% | 14 | 6 | 1.12M | 0.22 |
| Same optimizer, rolling average instead of model | 21.66M | ₹9,98,100 | 2.17M | 11.14M | 57% | 11 | 5 | 3.36M | 0.02 |
| Most-followed proxy (top total past views) | 10.95M | ₹9,99,600 | 1.10M | 7.50M | 25% | 8 | 0 | 1.10M | 0.14 |
| Most-followed proxy, same brand-safety filter | 10.95M | ₹9,99,600 | 1.10M | 7.50M | 25% | 8 | 0 | 1.10M | 0.14 |
| Most-followed, brand-relevant creators only (fit >= 0.3) | 8.38M | ₹9,90,200 | 846K | 7.68M | 21% | 10 | 1 | 858K | 0.55 |

Median of 200 random portfolios: 2.96M. SpendRight beat 95% of them.

### Sensitivity to the simulated rate card (actual later views)

| Simulated rate card | SpendRight | Model only | Rolling avg | Most-followed |
|---|---|---|---|---|
| Tier card (shipped) | 8.84M | 7.59M | 21.66M | 10.95M |
| Price proportional to past views | 5.30M | 6.08M | 19.63M | 5.85M |
| One flat price (₹50,000) | 70.62M | 76.77M | 58.92M | 42.73M |

Median-post basis uses each creator's median later post instead of the mean, so one viral video counts less. Brand fit is our own TF-IDF score, not an outcome.

### Robustness across briefs and budgets (actual later views)

| Brief | Budget | SpendRight | Most-followed | Most-followed, relevant only | Fit: ours / followed / relevant |
|---|---|---|---|---|---|
| Sunscreen / college students | ₹6,00,000 | 4.66M | 7.19M | 5.34M | 0.65 / 0.08 / 0.48 |
| Sunscreen / college students | ₹10,00,000 | 8.84M | 10.95M | 8.38M | 0.61 / 0.14 / 0.55 |
| Smartphone / young men | ₹6,00,000 | 3.79M | 7.19M | 3.28M | 0.62 / 0.06 / 0.58 |
| Smartphone / young men | ₹10,00,000 | 7.18M | 10.95M | 6.99M | 0.65 / 0.11 / 0.61 |
| Snack / families | ₹6,00,000 | 4.32M | 7.19M | 2.46M | 0.51 / 0.00 / 0.53 |
| Snack / families | ₹10,00,000 | 7.35M | 10.95M | 4.61M | 0.52 / 0.12 / 0.55 |
| Fashion / women | ₹6,00,000 | 2.98M | 7.19M | 2.81M | 0.82 / 0.00 / 0.49 |
| Fashion / women | ₹10,00,000 | 5.97M | 10.95M | 5.56M | 0.84 / 0.16 / 0.60 |

## Extra: Trend Scout direction check

| Trend Scout label | Topics | Mean change in share after T0 | Share that went up |
|---|---|---|---|
| Declining | 4 | +0.10 pts | 75% |
| Rising | 4 | -3.04 pts | 0% |
| Stable | 9 | +1.31 pts | 67% |
