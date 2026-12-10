"""Walk-forward evaluation with the harness's own run/score/labels, over two folds.

  fold A: fit on < 2025-04-01, forecast 2025-04-01 .. 2025-09-30
  fold B: fit on < 2025-10-01, forecast 2025-10-01 .. 2026-03-30   (the README's split)

    python experiments/run_eval.py --name full                       # default config
    python experiments/run_eval.py --name prior --cfg '{"mode":"prior"}'
Predictions and metrics are saved under experiments/results/.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import harness  # noqa: E402

FOLDS = {"A": ("2025-04-01", "2025-10-01"), "B": ("2025-10-01", None)}
OUT = ROOT / "experiments" / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--folds", default="A,B")
    ap.add_argument("--model", default=str(ROOT / "model.py"))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ["MODEL_CFG"] = a.cfg
    algos, trades, market = harness.load(ROOT / "data")
    data_end = str((trades.entry_time.max().normalize() + pd.Timedelta(days=1)).date())
    rows = {}
    for f in a.folds.split(","):
        start, end = FOLDS[f]
        end = end or data_end
        t0 = time.time()
        pred, days, fit_sec = harness.run(Path(a.model), algos, trades, market, start, end)
        pred_sec = (time.time() - t0 - fit_sec) / max(len(days), 1)
        sc = harness.score(pred, harness.labels(trades, algos, days))
        sc.update(fit_sec=round(fit_sec, 1), pred_sec_per_day=round(pred_sec, 3))
        rows[f] = sc
        pred.to_parquet(OUT / f"{a.name}_{f}.parquet")
        print(f"[{a.name}] fold {f}: " + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in sc.items()), flush=True)
    res = {"name": a.name, "cfg": json.loads(a.cfg), "folds": rows}
    (OUT / f"{a.name}.json").write_text(json.dumps(res, indent=2, default=float))
    print(pd.DataFrame(rows).round(4).to_string())


if __name__ == "__main__":
    main()
