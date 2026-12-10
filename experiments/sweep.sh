#!/bin/bash
# Regularisation sweep: each config on the holdouts of both folds (last 20% of each fold's training period).
cd "$(dirname "$0")/.."
export MODEL_THREADS=4
run() { name=$1; cfg=$2
  for st in 2025-04-01 2025-10-01; do
    .venv/bin/python experiments/diag.py "$cfg" $st 2>&1 | grep -E "ep |best" > experiments/logs/sweep_${name}_${st}.log
  done; echo "done $name"; }
run base   '{"epochs":15,"patience":5}' &
run small  '{"epochs":15,"patience":5,"d":32,"layers":1,"drop":0.3,"algo_emb":false,"wd":0.1,"lr":5e-4}' &
wait
run small_lam '{"epochs":15,"patience":5,"d":32,"layers":1,"drop":0.3,"algo_emb":false,"wd":0.1,"lr":5e-4,"lam":0.3}' &
run noemb  '{"epochs":15,"patience":5,"algo_emb":false,"drop":0.25}' &
wait
