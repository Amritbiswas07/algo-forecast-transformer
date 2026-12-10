"""Score calibration variants on the SAME raw forecasts (dumped by model.py when MODEL_DUMP is set).

The online variants replay what predict() does: on day t, use stored raw forecasts and realised outcomes of
sessions [t-1-W, t-2] only. Realised outcomes come from the full label file here (predict uses the visible
trades; they differ for ~0.5 % of positions), so this is a diagnostic, confirmed afterwards by a harness run.

    python experiments/calib_eval.py experiments/dumps/full_B.pkl [more dumps]
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import harness  # noqa: E402
from model import calibrate  # noqa: E402

algos, trades, market = harness.load(ROOT / "data")
sessions = pd.DatetimeIndex(market["nifty"].index.normalize().unique()).sort_values()
IDENT = {"a": 1.0, "b": 0.0, "s_lo": 1.0, "s_hi": 1.0}


def apply(lg, q, c):
    p = 1 / (1 + np.exp(-(c["a"] * lg + c["b"])))
    return np.clip(p, .001, .999), q[..., 1] - c["s_lo"] * (q[..., 1] - q[..., 0]), q[..., 1], q[..., 1] + c["s_hi"] * (q[..., 2] - q[..., 1])


def run(path):
    d = pickle.load(open(path, "rb"))
    raw, cfit, names = d["raw"], d["calib_fit"], d["algos"]
    days = sorted(raw)
    y = harness.labels(trades, algos, days)
    yf = y.pivot(index="day", columns="algo", values="fired").reindex(index=days, columns=names)
    yr = y.pivot(index="day", columns="algo", values="ret_pct").reindex(index=days, columns=names)
    act = yf.notna().to_numpy(); F = yf.fillna(0).to_numpy(); R = yr.fillna(0).to_numpy()
    LG = np.stack([raw[x][0] for x in days]); Q = np.stack([raw[x][1] for x in days])
    pos = {x: sessions.get_loc(x) for x in days}
    eval_days = [i for i, x in enumerate(days) if x >= pd.Timestamp("2025-04-01") and
                 (path.endswith("_B.pkl") and x >= pd.Timestamp("2025-10-01") or not path.endswith("_B.pkl"))]
    hold_idx = [i for i in range(len(days)) if i not in set(eval_days)]

    def score(cal_fn):
        P, L, M, H, YF, YR, A = [], [], [], [], [], [], []
        for i in eval_days:
            c = cal_fn(i)
            p, lo, md, hi = apply(LG[i], Q[i], c)
            P.append(p); L.append(lo); M.append(md); H.append(hi); YF.append(F[i]); YR.append(R[i]); A.append(act[i])
        P, L, M, H, YF, YR, A = map(np.stack, (P, L, M, H, YF, YR, A))
        from sklearn.metrics import roc_auc_score
        brier = np.mean((P[A] - YF[A]) ** 2); auc = roc_auc_score(YF[A], P[A])
        m = A & (YF > 0); y_ = YR[m]
        qs = np.sort(np.c_[L[m], M[m], H[m]], 1)
        pin = np.mean([np.mean(np.maximum(t * (y_ - qs[:, k]), (t - 1) * (y_ - qs[:, k]))) for k, t in enumerate((.1, .5, .9))])
        cov = np.mean((y_ >= qs[:, 0]) & (y_ <= qs[:, 2]))
        return f"auc {auc:.4f} brier {brier:.4f} pinball {pin:.4f} cov {cov:.3f}"

    def online(W, n0, toward, platt=True):
        def f(i):
            t = pos[days[i]]
            win = [j for j in range(len(days)) if t - 1 - W <= pos[days[j]] <= t - 2]
            if len(win) < 10:
                return toward
            w_ = calibrate(LG[win], Q[win], act[win], F[win], R[win], a_fixed=toward["a"])
            n = float((act[win] & (F[win] > 0)).sum()); w = n / (n + n0)
            c = {k: (1 - w) * toward[k] + w * w_[k] for k in toward}
            if not platt:
                c["a"], c["b"] = toward["a"], toward["b"]
            return c
        return f

    print(f"\n{path}  fit-time calib {({k: round(v, 3) for k, v in cfit.items()})}")
    print("  none (raw)                 ", score(lambda i: IDENT))
    print("  static (fit-time holdout)  ", score(lambda i: cfit))
    print("  online->fit  W40 n0=800    ", score(online(40, 800, cfit)))
    print("  online->ident W40 n0=800   ", score(online(40, 800, IDENT)))
    print("  online->ident W40, widths only", score(online(40, 800, IDENT, platt=False)))
    print("  online->ident W60 n0=1500, widths only", score(online(60, 1500, IDENT, platt=False)))
    print("  online->ident W20 n0=400, widths only", score(online(20, 400, IDENT, platt=False)))


for p in sys.argv[1:]:
    run(p)
