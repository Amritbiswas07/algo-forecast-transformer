"""Compare saved walk-forward predictions: per-fold metrics, per-category breakdown, and a day-level
bootstrap CI for (model - baseline). Days are resampled, not rows, because the 144 algos on one day are
correlated (shared expiry schedule, shared market, near-duplicate variants).

    python experiments/compare.py baseline prior_online full
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import harness  # noqa: E402

RES = ROOT / "experiments" / "results"
algos, trades, market = harness.load(ROOT / "data")
cat = algos.set_index("algo").category


def metrics(x):
    f = x[x.fired == 1]
    q = np.sort(f[["q10", "q50", "q90"]].to_numpy(), axis=1)
    y = f.ret_pct.to_numpy()
    pin = np.mean([np.mean(np.maximum(t * (y - q[:, i]), (t - 1) * (y - q[:, i]))) for i, t in enumerate((.1, .5, .9))])
    return {"auc": roc_auc_score(x.fired, x.p_fire) if x.fired.nunique() > 1 else np.nan,
            "brier": np.mean((x.p_fire - x.fired) ** 2), "pinball": pin,
            "cov": np.mean((y >= q[:, 0]) & (y <= q[:, 2])), "cov_err": abs(np.mean((y >= q[:, 0]) & (y <= q[:, 2])) - 0.8)}


def load(name, fold):
    p = pd.read_parquet(RES / f"{name}_{fold}.parquet")
    y = harness.labels(trades, algos, p.day.unique())
    return y.merge(p, on=["algo", "day"], how="left")


def main(names, B=500):
    base = names[0]
    for fold in "AB":
        X = {n: load(n, fold) for n in names if (RES / f"{n}_{fold}.parquet").exists()}
        print(f"\n=== fold {fold} ===")
        print(pd.DataFrame({n: metrics(x) for n, x in X.items()}).round(4).to_string())
        days = X[base].day.unique()
        rng = np.random.default_rng(0)
        idx = {n: {d: g for d, g in x.groupby("day")} for n, x in X.items()}
        boots = {n: [] for n in X if n != base}
        for _ in range(B):
            s = rng.choice(days, len(days), replace=True)
            mb = metrics(pd.concat([idx[base][d] for d in s]))
            for n in boots:
                mn = metrics(pd.concat([idx[n][d] for d in s]))
                boots[n].append({k: mn[k] - mb[k] for k in mn})
        for n, bl in boots.items():
            df = pd.DataFrame(bl)
            print(f"  {n} - {base}: " + ", ".join(
                f"{k} {df[k].mean():+.4f} [{df[k].quantile(.025):+.4f}, {df[k].quantile(.975):+.4f}]" for k in ["auc", "brier", "pinball", "cov_err"]))
        print("  per category (last model):")
        last = list(X)[-1]
        xs = X[last].assign(category=X[last].algo.map(cat))
        xb = X[base].assign(category=X[base].algo.map(cat))
        rows = {}
        for c, g in xs.groupby("category"):
            mb, mn = metrics(xb[xb.category == c]), metrics(g)
            rows[c] = {"auc": mn["auc"], "auc_base": mb["auc"], "pin": mn["pinball"], "pin_base": mb["pinball"], "cov": mn["cov"]}
        print(pd.DataFrame(rows).T.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1:])
