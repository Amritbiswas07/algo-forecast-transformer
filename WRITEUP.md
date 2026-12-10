# Forecasting algo firing and returns: write-up

## 1. What the data says (and what that implies for the design)

Measured on the data before any modelling:

- **Firing follows the expiry cycle, differently per category.** Option-buying algos fire on 9 % of expiry days but 42 % of days two or three sessions before; strangles fire on 36 % of expiry days and 3 % three sessions out. The baseline's flat 60-session rate averages this away.
- **Behaviour drifts.** A 40-session half-life beats 250 (fold A Brier 0.1237 vs 0.1288). Lag-1 autocorrelation of firing is only 0.05.
- **Return scale is predictable; location is not.** Recent mean |return| correlates about 0.4 with today's |return|. Means barely move with VIX or DTE.
- **30 % of yesterday's positions are still open at 08:45** (0.5 % two sessions back), so naive recent-activity features are biased.
- **The 144 algos form about 81 independent groups.** Many pairs fire identically with return correlation above 0.99.

## 2. Architecture

```
trades visible at D 08:45 ─┐
bars before D ─────────────┼─> features.py ─> (a) empirical-Bayes prior  P(fire | algo, DTE), return quantiles
expiry calendar ───────────┘                 (b) token grid: 144 algos x (40 history tokens + 1 "today" token)
                                                          │
                                        net.py: axial transformer (2 blocks, d=64)
                                          temporal attention within each algo's sequence
                                          cross-sectional attention across the 144 "today" tokens
                                                          │
                              heads output CORRECTIONS to (a): fire logit += delta;
                              quantiles = prior median shifted, lower/upper half-widths rescaled
                                                          │
            predict(): prior + w * (network - prior), w re-chosen daily from the last 40 sessions' realised loss;
                       quantile half-widths re-fitted on the same window (shrunk toward 1)
```

- **Empirical-Bayes prior.** Category×DTE rate → algo rate → algo×DTE cell, each shrunk toward the level above and weighted by recency. Return quantiles average a 30-day and a 120-day lookback, shrunk toward category quantiles. It is causal (it only uses sessions up to D−2), so its forecasts on the training days are genuinely out of sample.
- **Tokens.** There is one token per (algo, past session). It holds the visible firing, return and positions, the DTE and expiry flags, and the day's market summary (index returns, gap, range, realised volatility, open and close moves, VIX). Each algo also gets one "today" token: the prior, recency rates, return scale, overnight-holding share, D's calendar and regime ratios.
- **Why a residual on the prior.** The output layers are zero-initialised, so an untrained network reproduces the prior exactly. Training can only move away from it where holdout loss improves. Each head is early-stopped separately against epoch 0 (the prior itself).
- **Why axial attention.** It matches the data's two correlation structures: each algo's own cadence (time axis) and same-day co-movement of variants (algo axis). Cross-sectional attention runs on the "today" tokens only, because running it at all 41 positions cost about 30× more compute.
- **Training.** BCE (p_fire) + pinball (q10/50/90, fired days only), AdamW with a one-cycle schedule. Five seeds are early-stopped on the last 20 % of the training days, then refitted on all days with the chosen epochs. Fit ≈ 25–35 min on an 8-core CPU (within the 2 h limit); predict < 0.5 s/day.

## 3. Validation

- **One code path for train and serve.** For every past day the features are rebuilt from exactly the trades with `exit_time < D 08:45` and the bars before D. `experiments/check_parity.py` asserts, on 25 random days, that the training features equal what `predict` builds from the harness's inputs, and that corrupting future trades changes nothing. Training also drops the last 3 sessions before the window, whose labels are incomplete because positions are still open.
- **Two walk-forward folds through the harness's own `run`/`score`:** A (fit < 2025-04-01, test Apr–Sep 2025) and B (fit < 2025-10-01, test Oct 2025–Mar 2026, the README split). CIs come from a day-level bootstrap (`experiments/compare.py`); days are resampled, not rows, because algos on the same day are correlated.
- **Selection discipline.** Prior hyperparameters were tuned on fold A only and then confirmed on B. Calibration and blending choices were adopted only when they won on both folds. Fold B was still *looked at* for those choices, so its numbers are mildly optimistic. The hidden period is the real test.

**Results** (harness `score`, 18,000 / 17,568 rows; coverage target 0.80). Brackets: 95 % day-bootstrap CI of the difference vs the baseline.

| model | AUC A / B | Brier A / B | pinball A / B | coverage A / B |
|---|---|---|---|---|
| baseline (`baseline_model.py`) | 0.710 / 0.693 | 0.1663 / 0.1756 | 0.7560 / 0.6961 | 0.877 / 0.851 |
| empirical-Bayes prior only | 0.867 / 0.843 | 0.1237 / 0.1359 | 0.7374 / 0.6830 | 0.828 / 0.806 |
| transformer, raw (no online blend) | 0.866 / 0.843 | 0.1241 / 0.1360 | 0.7318 / 0.7028 | 0.831 / 0.746 |
| **final: transformer + online blend** | **0.867 / 0.843** | **0.1239 / 0.1359** | **0.7333 / 0.6850** | **0.830 / 0.797** |
| ablation: no residual on prior (3 seeds) | 0.867 / 0.847 | 0.1238 / 0.1347 | 0.7501 / 0.7074 | 0.847 / 0.802 |

- **Final vs baseline:** AUC +0.157 [+0.135, +0.181] / +0.150 [+0.124, +0.177]; Brier −0.043 [−0.049, −0.036] / −0.040 [−0.048, −0.032]; pinball −0.022 [−0.033, −0.012] / −0.011 [−0.019, −0.002].
- **Final vs prior only:** every difference's CI contains zero (e.g. pinball −0.004 [−0.011, +0.003] on A, +0.002 [−0.001, +0.006] on B). The network earns its place only on A's quantiles, and the online blend stops it from hurting on B.
- **No-residual ablation:** firing is tied with the final model (B Brier −0.001, CI includes 0). Quantiles are significantly worse than the prior on both folds (+0.013 and +0.024 pinball). Anchoring the outputs to the prior matters mainly for returns.
- **Cost:** fit took 51–57 min per fold on 3 threads with three runs sharing an 8-core CPU (22–35 min alone). Predict takes 0.1–0.4 s/day.

## 4. What didn't work

- **The transformer adds little beyond the prior.** A gradient-boosting probe on the same features couldn't beat the prior on firing either (holdout log-loss 0.416 vs 0.403, then 0.378 vs 0.374). Very little learnable signal is left once algo × expiry-cycle × recency is modelled.
- **Learned quantile corrections overfit the regime.** The network learned to narrow intervals in 2024–25 (when the prior's intervals were too wide). That helped on fold A (pinball 0.7318 vs 0.7374) and hurt on fold B (0.7028 vs 0.6830, coverage 0.75), when volatility rose in Jan–Mar 2026. This is why the final model blends online.
- **A scale-only quantile head** (median pinned to the prior) was no better (raw pinball 0.7372 / 0.6989).
- **Static holdout calibration went stale.** Platt scaling worsened Brier on both folds, and width calibration pulled fold-B coverage to 0.735.
- **Long-memory priors** (250-session half-life, 120-day quantile window) and **quantiles conditioned on algo × DTE** (pinball 0.732 vs 0.706 in an early check) were worse.
- **Smaller or more regularised networks** (d=32, one layer, no algo embedding) fitted less without generalising better.

## 5. Limits

- **Most of the skill is the expiry calendar plus recency.** If the algos' logic or the exchange's expiry schedule changes, the prior adapts with roughly a 40-session lag. The online blend and width calibration adapt over a 40-session window, not instantly.
- **Returns are close to unpredictable at 08:45.** Pinball beats the baseline by only 1–3 %, though the day-bootstrap CIs exclude zero on both folds. Almost all of that gain comes from per-algo scale, not location.
- **Effective sample size is about 81 groups over about 550 days.** Per-algo estimates for rarely firing algos stay noisy.
- **The calendar fallback** (if the grader's calendar lacked a date) assumes the last known expiry weekday.
- **Outside the scope of the inputs:** intraday triggers on day D, news, and algos being switched on or off by their operators.

_Time spent: about 2.5 days._ Code: `model.py` (fit/predict, training, online blend), `features.py` (leak-safe features, priors), `net.py` (transformer); `experiments/` holds every script behind the numbers above.
