"""Fast training diagnostics (no harness): train one seed on fold-B training days, report holdout BCE / pinball
per epoch against the prior (epoch 0). Usage: python experiments/diag.py '{"d":32}' """
import os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["MODEL_CFG"] = sys.argv[1] if len(sys.argv) > 1 else "{}"
import pandas as pd
import harness
from model import Model
algos, trades, market = harness.load(ROOT / "data")
start = pd.Timestamp(sys.argv[2] if len(sys.argv) > 2 else "2025-10-01")
tr = trades[trades.exit_time < start + pd.Timedelta(hours=8, minutes=45)]
mk = {k: (v if k == "expiry_calendar" else v[v.index < start]) for k, v in market.items()}
m = Model(); m.cfg["verbose"] = 2
days, sessions, targets = m.build_days(algos, tr, mk)
n_hold = max(40, int(len(days) * m.cfg["holdout_frac"]))
t0 = time.time()
net, ep = m._train(days[:-n_hold], days[-n_hold:], seed=0)
print(f"best epoch {ep}, {time.time()-t0:.0f}s")
