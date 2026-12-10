"""Online prior/network blending, replayed on dumped raw forecasts.

Each day t: for w on a grid, the blended forecast is prior + w * (network - prior) (the network already outputs
prior + correction, so w scales the correction). w is chosen to minimise the loss over sessions [t-1-W, t-2]
(log-loss for p_fire, pinball for the quantiles), then the adopted width calibration is applied.

    python experiments/combo_eval.py experiments/dumps/prior_B.pkl experiments/dumps/full_B.pkl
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
GRID = np.linspace(0, 1, 11)


def main(prior_path, net_path, W=40, n0_cal=800.0, eval_from=None):
    P, N = pickle.load(open(prior_path, "rb")), pickle.load(open(net_path, "rb"))
    days = sorted(set(P["raw"]) & set(N["raw"]))
    names = N["algos"]
    y = harness.labels(trades, algos, days)
    yf = y.pivot(index="day", columns="algo", values="fired").reindex(index=days, columns=names)
    yr = y.pivot(index="day", columns="algo", values="ret_pct").reindex(index=days, columns=names)
    act = yf.notna().to_numpy(); F = yf.fillna(0).to_numpy(); R = yr.fillna(0).to_numpy()
    LP = np.stack([P["raw"][d][0] for d in days]); QP = np.stack([P["raw"][d][1] for d in days])
    LN = np.stack([N["raw"][d][0] for d in days]); QN = np.stack([N["raw"][d][1] for d in days])
    pos = np.array([sessions.get_loc(d) for d in days])
    ev = [i for i, d in enumerate(days) if d >= pd.Timestamp(eval_from)]

    def ll(lg, i):
        p = np.clip(1 / (1 + np.exp(-lg)), 1e-4, 1 - 1e-4)
        return -np.mean((F[i] * np.log(p) + (1 - F[i]) * np.log(1 - p))[act[i]])

    def pin(q, i):
        m = act[i] & (F[i] > 0); y_ = R[i][m]; qq = np.sort(q[i][m], -1)
        return np.mean([np.mean(np.maximum(t * (y_ - qq[:, k]), (t - 1) * (y_ - qq[:, k]))) for k, t in enumerate((.1, .5, .9))])

    def evaluate(mode):
        out = {"lg": [], "q": [], "i": [], "wf": [], "wq": []}
        for i in ev:
            t = pos[i]
            win = np.flatnonzero((pos >= t - 1 - W) & (pos <= t - 2))
            if mode == "prior":
                wf = wq = 0.0
            elif mode == "net":
                wf = wq = 1.0
            else:
                wf = GRID[np.argmin([ll(LP[win] + g * (LN[win] - LP[win]), np.arange(len(win))[:, None].T[0] if False else win) for g in GRID])] if len(win) >= 10 else 0.5
                wq = GRID[np.argmin([pin(QP + g * (QN - QP), win) for g in GRID])] if len(win) >= 10 else 0.5
            lg = LP[i] + wf * (LN[i] - LP[i])
            Qb = QP + wq * (QN - QP)
            # adopted width calibration on the blended forecasts (online, shrunk toward identity)
            if len(win) >= 10:
                c = calibrate(LP[win], Qb[win], act[win], F[win], R[win], a_fixed=1.0)
                n = float((act[win] & (F[win] > 0)).sum()); w = n / (n + n0_cal)
                s_lo, s_hi = (1 - w) + w * c["s_lo"], (1 - w) + w * c["s_hi"]
            else:
                s_lo = s_hi = 1.0
            q = Qb[i].copy()
            q = np.stack([q[:, 1] - s_lo * (q[:, 1] - q[:, 0]), q[:, 1], q[:, 1] + s_hi * (q[:, 2] - q[:, 1])], -1)
            out["lg"].append(lg); out["q"].append(q); out["i"].append(i); out["wf"].append(wf); out["wq"].append(wq)
        I = out["i"]; L = np.stack(out["lg"]); Q = np.stack(out["q"])
        p = 1 / (1 + np.exp(-L)); A = act[I]; Fy = F[I]; Ry = R[I]
        from sklearn.metrics import roc_auc_score
        brier = np.mean((p[A] - Fy[A]) ** 2); auc = roc_auc_score(Fy[A], p[A])
        m = A & (Fy > 0); qq = np.sort(Q[m], -1); y_ = Ry[m]
        pb = np.mean([np.mean(np.maximum(t * (y_ - qq[:, k]), (t - 1) * (y_ - qq[:, k]))) for k, t in enumerate((.1, .5, .9))])
        cov = np.mean((y_ >= qq[:, 0]) & (y_ <= qq[:, 2]))
        return f"auc {auc:.4f} brier {brier:.4f} pinball {pb:.4f} cov {cov:.3f} | mean w_fire {np.mean(out['wf']):.2f} w_quant {np.mean(out['wq']):.2f}"

    print(f"\n{Path(net_path).name} vs {Path(prior_path).name} (eval from {eval_from}, window {W})")
    for mode in ("prior", "net", "online-blend"):
        print(f"  {mode:13s}", evaluate(mode))


if __name__ == "__main__":
    pp, npth = sys.argv[1], sys.argv[2]
    main(pp, npth, eval_from="2025-10-01" if pp.endswith("_B.pkl") else "2025-04-01")
