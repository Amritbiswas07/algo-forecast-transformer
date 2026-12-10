# algo-forecast-transformer

Forecasts, each morning at 08:45, whether each of a set of systematic options strategies will trade today (`p_fire`) and the 10th/50th/90th percentiles of its return if it does.

The core is an **axial transformer** over a grid of algos × recent sessions. It outputs corrections to an empirical-Bayes prior built from the option-expiry cycle and recent behaviour, and an online blend picks between the two each day.

- [`WRITEUP.md`](../WRITEUP.md): architecture, validation, results and limits.
- [`model.py`](../model.py): `Model.fit()` / `Model.predict()`, training and the online blend.
- [`features.py`](../features.py): leak-safe features and the empirical-Bayes priors.
- [`net.py`](../net.py): the transformer.
- [`experiments/`](../experiments): walk-forward evaluation, leak/parity test, tuning and comparison scripts.

## Running

```bash
pip install -r requirements.txt
```

The data and the evaluation harness belong to the assignment and are **not** included in this repository. With them in place (`data/` and `harness.py` next to `model.py`):

```bash
python harness.py --model model.py --val-start 2025-10-01
```

Set `MODEL_CFG='{"mode":"prior"}'` to run only the statistical prior (it fits in seconds).
