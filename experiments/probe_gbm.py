"""Is there signal beyond the empirical-Bayes prior? Train a gradient-boosted model on the same query features
(+ last-session market state) and compare holdout log-loss / pinball with the prior alone.
Not part of the submission: a diagnostic for how much a learned model can add."""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["MODEL_CFG"] = '{"verbose": false}'
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import log_loss, roc_auc_score
import harness
from model import Model
algos, trades, market = harness.load(ROOT / "data")
for start in ["2025-04-01", "2025-10-01"]:
    st = pd.Timestamp(start)
    tr = trades[trades.exit_time < st + pd.Timedelta(hours=8, minutes=45)]
    mk = {k: (v if k == "expiry_calendar" else v[v.index < st]) for k, v in market.items()}
    m = Model(); days, sessions, targets = m.build_days(algos, tr, mk)
    def mat(ds):
        X, P, Y, R, A = [], [], [], [], []
        for d in ds:
            a = d["active"]
            x = np.c_[d["q_num"], d["h_mkt"][:, -1][None].repeat(len(a), 0), d["q_dte"], m.fb.cat, m.fb.und, d["h_num"][:, -5:, 1]]
            X.append(x[a]); P.append(d["prior_p"][a]); Y.append(d["y_fire"][a]); R.append(d["y_ret"][a]); A.append(d["prior_q"][a])
        return map(np.concatenate, (X, P, Y, R, A))
    n = int(len(days) * 0.8)
    Xtr, Ptr, Ytr, Rtr, Qtr = mat(days[:n]); Xho, Pho, Yho, Rho, Qho = mat(days[n:])
    g = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=200,
                                       l2_regularization=1.0, early_stopping=True, random_state=0).fit(Xtr, Ytr)
    ph = g.predict_proba(Xho)[:, 1]
    print(f"[holdout before {start}] FIRE prior: logloss {log_loss(Yho, Pho):.4f} auc {roc_auc_score(Yho, Pho):.4f} | "
          f"GBM: logloss {log_loss(Yho, ph):.4f} auc {roc_auc_score(Yho, ph):.4f}")
    def pin(q, y, t): e = y - q; return np.mean(np.maximum(t * e, (t - 1) * e))
    f, fh = Ytr > 0, Yho > 0
    pp = np.mean([pin(Qho[fh, i], Rho[fh], t) for i, t in enumerate((.1, .5, .9))])
    pg = []
    for i, t in enumerate((.1, .5, .9)):
        r = HistGradientBoostingRegressor(loss="quantile", quantile=t, max_iter=200, learning_rate=0.03, max_leaf_nodes=15,
                                          min_samples_leaf=200, random_state=0).fit(Xtr[f], Rtr[f])
        pg.append(pin(r.predict(Xho[fh]), Rho[fh], t))
    print(f"[holdout before {start}] QUANT prior pinball {pp:.4f} | GBM pinball {np.mean(pg):.4f}")
