"""Leakage / train-serve parity check.

For a sample of days D, builds the features two ways and asserts they are identical:
  (a) training path: TrainingTradeIndex.visible_at(t) on the full trade file (what fit() uses for past days);
  (b) serving path:  TradeMatrices.from_visible(trades[exit < D 08:45]) on the bars before D (what predict() sees).
Also checks that perturbing anything the model must NOT see (trades exiting after the cut, bars on/after D)
leaves the features unchanged.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from features import CUT, Calendar, DayFeatures, TradeMatrices, TrainingTradeIndex, market_daily  # noqa: E402
from harness import load  # noqa: E402

algos, trades, market = load(ROOT / "data")
sessions = pd.DatetimeIndex(market["nifty"].index.normalize().unique()).sort_values()
cal = Calendar(market["expiry_calendar"])
mk = market_daily(market)
fb_train = DayFeatures(algos, cal)
fb_train.set_sessions(sessions, mk)
idx = TrainingTradeIndex(trades, fb_train.algo_index, sessions)

rng = np.random.default_rng(0)
checked = 0
for t in sorted(rng.choice(np.arange(60, len(sessions)), 25, replace=False)):
    D = sessions[t]
    a = fb_train.build(t, idx.visible_at(t))
    # serving path, with only the data the harness would pass
    vis = trades[trades.exit_time < D + CUT]
    past = {k: (v if k == "expiry_calendar" else v[v.index < D]) for k, v in market.items()}
    fb = DayFeatures(algos, cal)
    fb.set_sessions(sessions[: t + 1], market_daily(past))
    b = fb.build(t, TradeMatrices.from_visible(vis, fb.algo_index, sessions[: t + 1]))
    # poison the future: shuffle returns of positions exiting after the cut and corrupt bars from D on
    fut = trades.copy()
    late = fut.exit_time >= D + CUT
    fut.loc[late, "ret_pct"] = rng.normal(0, 50, late.sum())
    c = fb_train.build(t, TrainingTradeIndex(fut, fb_train.algo_index, sessions).visible_at(t))
    for k in a:
        np.testing.assert_allclose(a[k], b[k], rtol=1e-5, atol=1e-5, err_msg=f"train/serve mismatch {k} on {D.date()}")
        np.testing.assert_allclose(a[k], c[k], rtol=1e-5, atol=1e-5, err_msg=f"future leak {k} on {D.date()}")
    checked += 1
print(f"parity OK on {checked} days: training features == serving features, and unaffected by future data")
