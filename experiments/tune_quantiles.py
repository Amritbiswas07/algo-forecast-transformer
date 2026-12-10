"""Quantile-prior variants, selected on fold A and reported on fold B: single windows vs averaging the quantile
forecasts of several windows (Vincentisation), and shrinking the median toward zero."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from features import Calendar, DayFeatures, TrainingTradeIndex, market_daily, quantile_prior  # noqa: E402
from harness import load  # noqa: E402
algos, trades, market = load(ROOT / "data")
sessions = pd.DatetimeIndex(market["nifty"].index.normalize().unique()).sort_values()
fb = DayFeatures(algos, Calendar(market["expiry_calendar"])); fb.set_sessions(sessions, market_daily(market))
idx = TrainingTradeIndex(trades, fb.algo_index, sessions)
W = [20, 30, 60, 120, 250]
for fold, (lo, hi) in {"A": ("2025-04-01", "2025-10-01"), "B": ("2025-10-01", "2026-04-01")}.items():
    ts = np.flatnonzero((sessions >= lo) & (sessions < hi))
    Q = {w: [] for w in W}; Y = []
    for t in ts:
        v = idx.visible_at(t)
        m = (fb.active[:, t] > 0) & (idx.labels_fired[:, t] > 0)
        for w in W:
            Q[w].append(quantile_prior(v.fired, v.ret, fb.cat, t, window=w, n0=5)[0][m])
        Y.append(idx.labels_ret[m, t])
    Q = {w: np.concatenate(q) for w, q in Q.items()}; y = np.concatenate(Y)
    def pin(q):
        q = np.sort(q, 1); return np.mean([np.mean(np.maximum(t * (y - q[:, i]), (t - 1) * (y - q[:, i]))) for i, t in enumerate((.1, .5, .9))]), np.mean((y >= q[:, 0]) & (y <= q[:, 2]))
    print(f"fold {fold}")
    for w in W: print(f"  window {w:3d}: pinball {pin(Q[w])[0]:.4f} cov {pin(Q[w])[1]:.3f}")
    for combo in [(30, 120), (20, 60, 250), (30, 60, 120), (30, 60, 120, 250), (20, 30, 60, 120, 250)]:
        q = np.mean([Q[w] for w in combo], 0); print(f"  avg {combo}: pinball {pin(q)[0]:.4f} cov {pin(q)[1]:.3f}")
    q = np.mean([Q[w] for w in (30, 60, 120, 250)], 0)
    for c in (1.0, 0.75, 0.5):
        qq = q.copy(); shift = q[:, 1] * (1 - c); qq -= shift[:, None]
        print(f"  avg(30,60,120,250) median*{c}: pinball {pin(qq)[0]:.4f}")
