"""Tune the empirical-Bayes prior's hyperparameters on fold A days ONLY (fold B stays untouched for testing).
Uses the training-path matrices, which check_parity.py shows equal what predict() sees."""
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from features import Calendar, DayFeatures, TrainingTradeIndex, fire_prior, market_daily, quantile_prior  # noqa: E402
from harness import load  # noqa: E402

algos, trades, market = load(ROOT / "data")
sessions = pd.DatetimeIndex(market["nifty"].index.normalize().unique()).sort_values()
fb = DayFeatures(algos, Calendar(market["expiry_calendar"]))
fb.set_sessions(sessions, market_daily(market))
idx = TrainingTradeIndex(trades, fb.algo_index, sessions)
import json
fold = sys.argv[1] if len(sys.argv) > 1 else "A"
HL = json.loads(sys.argv[2]) if len(sys.argv) > 2 else [40, 80, 150, 250, 1e9]
KAPPA = json.loads(sys.argv[3]) if len(sys.argv) > 3 else [2, 5, 10]
WIN = json.loads(sys.argv[4]) if len(sys.argv) > 4 else [30, 60, 120, 400]
N0 = json.loads(sys.argv[5]) if len(sys.argv) > 5 else [5, 10, 30]
lo, hi = {"A": ("2025-04-01", "2025-10-01"), "B": ("2025-10-01", "2026-04-01")}[fold]
ts = np.flatnonzero((sessions >= lo) & (sessions < hi))
vis = {t: idx.visible_at(t) for t in ts}


def fire_eval(**kw):
    P, Y = [], []
    for t in ts:
        pr = fire_prior(vis[t].fired, fb.active, fb.dte, fb.cat, t, **kw)
        act = fb.active[:, t] > 0
        P.append(pr[np.arange(fb.A), fb.dte[:, t]][act])
        Y.append(idx.labels_fired[act, t])
    P, Y = np.concatenate(P), np.concatenate(Y)
    return roc_auc_score(Y, P), brier_score_loss(Y, P), P.mean() - Y.mean()


print(f"fold {fold}: FIRE PRIOR (raw, uncalibrated)")
res = []
for hl, kappa, ma in product(HL, KAPPA, [20]):
    auc, br, bias = fire_eval(half_life=hl, kappa=kappa, m_algo=ma, m_cat=50)
    res.append((hl, kappa, ma, auc, br, bias))
df = pd.DataFrame(res, columns=["half_life", "kappa", "m_algo", "auc", "brier", "bias"]).sort_values("brier")
print(df.round(4).to_string(index=False))


def q_eval(window, n0):
    out = []
    for t in ts:
        q, _ = quantile_prior(vis[t].fired, vis[t].ret, fb.cat, t, window=window, n0=n0)
        m = (fb.active[:, t] > 0) & (idx.labels_fired[:, t] > 0)
        y = idx.labels_ret[m, t]
        for i, tau in enumerate((0.1, 0.5, 0.9)):
            e = y - q[m, i]
            out.append((i, np.maximum(tau * e, (tau - 1) * e).sum(), len(y)))
    tot = sum(o[1] for o in out) / sum(o[2] for o in out)
    return tot


print(f"\nfold {fold}: QUANTILE PRIOR (raw), mean pinball")
for w, n0 in product(WIN, N0):
    print(f"  window={w:4d} n0={n0:3d} pinball={q_eval(w, n0):.4f}")
