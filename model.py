"""Transformer forecaster for algo firing probability and conditional return quantiles.

fit(algos, trades, market)     called once with everything known before the evaluation window
predict(day, trades, market)   called each session day at 08:45; returns algo, p_fire, q10, q50, q90

Pipeline (details in WRITEUP.md):
  1. features.py rebuilds, for every past day D, exactly what is visible at D 08:45 (positions that exited before
     D 08:45, bars before D, the calendar) and turns it into a (algo x time) token grid plus an empirical-Bayes
     prior: P(fire | algo, sessions-to-expiry) and per-algo return quantiles.
  2. net.py: an axial transformer (temporal + cross-sectional attention) learns corrections to that prior.
  3. Seed ensemble, early stopping and calibration (Platt scaling for p_fire, half-width scaling for the
     quantiles) are fitted on the most recent 20 % of the training days, then the ensemble is refitted on all days.

Set MODEL_CFG='{"mode": "prior"}' (JSON) to run ablations, see DEFAULT_CFG.
"""
from __future__ import annotations

import copy
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from features import CATS, UNDS, Calendar, DayFeatures, TradeMatrices, TrainingTradeIndex, market_daily
from net import AlgoTransformer, loss_fn

DEFAULT_CFG = dict(
    mode="transformer",        # "transformer" | "prior" (empirical-Bayes table only, no network)
    L=40,                      # history tokens per algo
    d=64, heads=4, layers=2, drop=0.15,
    cross=True,                # cross-sectional attention
    use_prior=True,            # residual on the empirical-Bayes prior
    qhead="full",              # "full" (median shift + lower/upper widths) or "scale" (one width factor)
    algo_emb=True,
    use_mkt=True,
    lr=1e-3, wd=0.05, batch=8, epochs=30, patience=6, lam=1.0,
    seeds=5,
    holdout_frac=0.2,
    refit=True,                # refit the ensemble on all days after choosing epochs on the holdout
    calibrate=True,
    min_history=20,            # first training target = this many sessions into the data
    drop_tail=3,               # last sessions before the window: labels incomplete (positions still open)
    prior_kw=dict(half_life=40.0, kappa=2.0, m_algo=20.0, m_cat=50.0),     # tuned on fold A only
    qprior_kw=dict(windows=(30, 120), n0=5.0),
    blend=True,                # daily, choose how much of the network's correction to apply (0..1) from the
                               # realised losses of the last online_window sessions; prior-only mode has no network
    platt=False,               # Platt-scale p_fire on the holdout. Off: it worsened Brier on both folds
    online=True,               # re-fit the quantile half-width factors each day on a rolling window of own forecasts
    online_window=40,          # sessions of realised outcomes used
    online_n0=800.0,           # shrinkage (in fired observations) toward online_toward
    online_toward="identity",  # "identity" (factors 1) or "holdout" (fit-time factors). identity won on both folds
    verbose=True,
)

TENSOR_KEYS = ("h_num", "h_dte", "h_mkt", "q_num", "q_dte", "active", "prior_p", "prior_q")


def _cfg():
    c = copy.deepcopy(DEFAULT_CFG)
    over = json.loads(os.environ.get("MODEL_CFG", "{}") or "{}")
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(c.get(k), dict):
            c[k].update(v)
        else:
            c[k] = v
    return c


class Model:
    def __init__(self):
        self.cfg = _cfg()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(int(os.environ.get("MODEL_THREADS", max(1, min(8, os.cpu_count() or 1)))))

    def log(self, *a):
        if self.cfg["verbose"]:
            print("[model]", *a, flush=True)

    # ------------------------------------------------------------------------------------------- data
    def _setup(self, algos, market):
        self.algos = algos.reset_index(drop=True)
        self.cal = Calendar(market["expiry_calendar"])
        self.fb = DayFeatures(self.algos, self.cal, L=self.cfg["L"], prior_kw=self.cfg["prior_kw"],
                              qprior_kw=self.cfg["qprior_kw"])
        self.static = {
            "algo": np.arange(len(self.algos)),
            "cat": self.fb.cat.astype(np.int64),
            "und": self.fb.und.astype(np.int64),
        }

    def _norm_mkt(self, x):
        z = (x - self.mkt_mu) / self.mkt_sd
        z = np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)
        z = np.clip(z, -5, 5)
        return z if self.cfg["use_mkt"] else np.zeros_like(z)

    def _finish(self, f):
        f = dict(f)
        f["h_mkt"] = self._norm_mkt(f["h_mkt"]).astype(np.float32)
        if not self.cfg["use_prior"] and self.cfg["mode"] == "transformer":
            f["q_num"] = f["q_num"].copy()
            f["q_num"][:, :5] = 0.0                      # remove prior columns from the inputs
            f["q_num"][:, -1] = 0.0
            f["prior_q"] = np.repeat(self.base_q[None], len(f["prior_q"]), 0).astype(np.float32)
        return f

    def _batch(self, days):
        b = {k: torch.as_tensor(np.stack([d[k] for d in days])).to(self.device) for k in TENSOR_KEYS}
        B = len(days)
        for k, v in self.static.items():
            b[k] = torch.as_tensor(np.repeat(v[None], B, 0)).to(self.device)
        b["base_logit"] = torch.full(b["prior_p"].shape, float(self.base_logit), device=self.device)
        return b

    # ------------------------------------------------------------------------------------------- fit
    def build_days(self, algos, trades, market):
        """All training target days, each with exactly the information visible at its 08:45."""
        cfg = self.cfg
        self._setup(algos, market)
        sessions = pd.DatetimeIndex(market["nifty"].index.normalize().unique()).sort_values()
        self.mkt_daily = market_daily(market)
        mk = self.mkt_daily.reindex(sessions)
        self.mkt_mu = np.nanmean(mk.to_numpy(np.float64), 0)
        self.mkt_sd = np.nanstd(mk.to_numpy(np.float64), 0) + 1e-8
        self.fb.set_sessions(sessions, self.mkt_daily)
        idx = TrainingTradeIndex(trades, self.fb.algo_index, sessions)
        S = len(sessions)
        targets = list(range(cfg["min_history"], S - cfg["drop_tail"]))
        # pooled base rates (used by the no-prior ablation), from training labels only
        act = self.fb.active[:, targets] > 0
        yf, yr = idx.labels_fired[:, targets], idx.labels_ret[:, targets]
        self.base_q = np.quantile(yr[act & (yf > 0)], [0.1, 0.5, 0.9]).astype(np.float32)
        rate = float(yf[act].mean())
        self.base_logit = float(np.log(rate / (1 - rate)))
        days = []
        for t in targets:
            f = self._finish(self.fb.build(t, idx.visible_at(t)))
            f["y_fire"] = idx.labels_fired[:, t].astype(np.float32)
            f["y_ret"] = idx.labels_ret[:, t].astype(np.float32)
            days.append(f)
        return days, sessions, targets

    def fit(self, algos, trades, market):
        t0 = time.time()
        cfg = self.cfg
        torch.manual_seed(0)
        np.random.seed(0)
        days, sessions, targets = self.build_days(algos, trades, market)
        self.log(f"built {len(days)} training days in {time.time() - t0:.1f}s")

        n_hold = max(40, int(len(days) * cfg["holdout_frac"]))
        tr, ho = days[:-n_hold], days[-n_hold:]
        self.calib = {"a": 1.0, "b": 0.0, "s_lo": 1.0, "s_hi": 1.0}

        self.raw_hist = {}                                  # session date -> (raw logit, raw quantiles), out-of-sample
        self.hold_dates = [sessions[t] for t in targets[-n_hold:]]
        if cfg["mode"] == "prior":
            self.nets = []
            lg, q = self._prior_outputs(ho)                 # the prior is causal, so these are out-of-sample
            self._seed(lg, q, lg, q)
            if cfg["calibrate"]:
                self.calib = self._fit_calibration(lg, q, ho)
            self._set_calib_fit()
            self.log(f"prior-only fit done in {time.time() - t0:.1f}s, holdout calib={self.calib_holdout}")
            return

        # stage 1: train on the earlier 80 %, early-stop and calibrate on the latest 20 %
        nets, epochs = [], []
        for s in range(cfg["seeds"]):
            pair, eps = self._train(tr, ho, seed=s)
            nets.append(pair)
            epochs.append(eps)
        self.epochs = epochs
        stop = tuple(int(np.round(np.median([e[i] for e in epochs]))) for i in range(2))
        lg, q = self._net_outputs(nets, ho)                 # stage-1 nets never trained on the holdout
        lgp, qp = self._prior_outputs(ho)
        self._seed(lgp, qp, lg, q)
        if cfg["calibrate"]:
            self.calib = self._fit_calibration(lg, q, ho)
        self._set_calib_fit()
        # stage 2: refit on everything with the chosen number of epochs
        if cfg["refit"]:
            nets = [self._train(days, None, seed=100 + s, stop_at=stop)[0] for s in range(cfg["seeds"])]
        self.nets = nets
        self.log(f"fit done in {time.time() - t0:.1f}s; (fire, quantile) epochs per seed {epochs}, refit at {stop}; "
                 f"holdout calib={self.calib_holdout}, used={self.calib}")

    def _make_net(self):
        c = self.cfg
        d0 = self.fb
        return AlgoTransformer(len(self.algos), len(CATS), len(UNDS), len(d0.H_NUM), len(d0.Q_NUM),
                               len(self.mkt_mu), c["L"], d=c["d"], heads=c["heads"], layers=c["layers"],
                               drop=c["drop"], cross=c["cross"], use_prior=c["use_prior"],
                               algo_emb=c["algo_emb"], qhead=c["qhead"]).to(self.device)

    def _eval_loss(self, net, days, parts=False):
        net.eval()
        tot, n, tb, tp = 0.0, 0, 0.0, 0.0
        with torch.no_grad():
            for i in range(0, len(days), 16):
                b = self._batch(days[i:i + 16])
                yf = torch.as_tensor(np.stack([d["y_fire"] for d in days[i:i + 16]])).to(self.device)
                yr = torch.as_tensor(np.stack([d["y_ret"] for d in days[i:i + 16]])).to(self.device)
                lg, q = net(b)
                loss, bce, pin = loss_fn(lg, q, yf, yr, b["active"], self.cfg["lam"])
                k = len(days[i:i + 16])
                tot, tb, tp, n = tot + loss.item() * k, tb + bce.item() * k, tp + pin.item() * k, n + k
        if parts:
            return tot / max(n, 1), tb / max(n, 1), tp / max(n, 1)
        return tot / max(n, 1)

    def _train(self, tr, ho, seed, stop_at=None):
        """Train one seed. Each head is early-stopped on its own holdout loss (BCE for p_fire, pinball for the
        quantiles); epoch 0 is the untrained network, i.e. exactly the empirical-Bayes prior. Returns a
        (fire_net, quantile_net) pair and the two chosen epochs.

        With ho=None (refit on all days), trains with the same learning-rate schedule and snapshots the nets at
        the epochs given in stop_at=(fire_epoch, quantile_epoch).
        """
        c = self.cfg
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = self._make_net()
        opt = torch.optim.AdamW(net.parameters(), lr=c["lr"], weight_decay=c["wd"])
        steps = c["epochs"] * int(np.ceil(len(tr) / c["batch"]))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=c["lr"], total_steps=max(steps, 1), pct_start=0.1)
        snap = lambda: copy.deepcopy(net.state_dict())  # noqa: E731
        if ho is not None:
            _, bf, bq = self._eval_loss(net, ho, parts=True)
            self.log(f"seed {seed} ep 0 (prior) holdout bce {bf:.4f} pin {bq:.4f}")
            st_f = st_q = snap()
            ep_f = ep_q = 0
            n_ep = c["epochs"]
        else:
            ep_f, ep_q = stop_at
            st_f = snap() if ep_f == 0 else None
            st_q = snap() if ep_q == 0 else None
            n_ep = max(ep_f, ep_q)
        bad = 0
        for ep in range(1, n_ep + 1):
            net.train()
            order = rng.permutation(len(tr))
            for i in range(0, len(tr), c["batch"]):
                chunk = [tr[j] for j in order[i:i + c["batch"]]]
                b = self._batch(chunk)
                yf = torch.as_tensor(np.stack([d["y_fire"] for d in chunk])).to(self.device)
                yr = torch.as_tensor(np.stack([d["y_ret"] for d in chunk])).to(self.device)
                lg, q = net(b)
                loss, _, _ = loss_fn(lg, q, yf, yr, b["active"], c["lam"])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sched.step()
            if ho is None:
                if ep == ep_f:
                    st_f = snap()
                if ep == ep_q:
                    st_q = snap()
                continue
            _, vf, vq = self._eval_loss(net, ho, parts=True)
            improved = False
            if vf < bf - 1e-5:
                bf, st_f, ep_f, improved = vf, snap(), ep, True
            if vq < bq - 1e-5:
                bq, st_q, ep_q, improved = vq, snap(), ep, True
            bad = 0 if improved else bad + 1
            if c["verbose"] == 2 or (c["verbose"] and ep % 5 == 0):
                self.log(f"seed {seed} ep {ep} holdout bce {vf:.4f} pin {vq:.4f} (best fire @ {ep_f}, quantiles @ {ep_q})")
            if bad >= c["patience"]:
                break
        nf = self._make_net(); nf.load_state_dict(st_f); nf.eval()
        if ep_q == ep_f:
            nq = nf
        else:
            nq = self._make_net(); nq.load_state_dict(st_q); nq.eval()
        return (nf, nq), (ep_f, ep_q)

    # ------------------------------------------------------------------------------------------- outputs
    def _prior_outputs(self, days):
        lg = np.stack([np.log(np.clip(d["prior_p"], 1e-4, 1 - 1e-4) / (1 - np.clip(d["prior_p"], 1e-4, 1 - 1e-4)))
                       for d in days])
        q = np.stack([d["prior_q"] for d in days])
        return lg, q

    def _net_outputs(self, nets, days):
        lgs, qs = [], []
        with torch.no_grad():
            for i in range(0, len(days), 16):
                b = self._batch(days[i:i + 16])
                lg_m, q_m = [], []
                for nf, nq in nets:
                    of = nf(b)
                    oq = of if nq is nf else nq(b)
                    lg_m.append(of[0]); q_m.append(oq[1])
                lgs.append(torch.stack(lg_m).mean(0).cpu().numpy())
                qs.append(torch.stack(q_m).mean(0).cpu().numpy())
        return np.concatenate(lgs), np.concatenate(qs)

    def _seed(self, lgp, qp, lgn, qn):
        """Out-of-sample raw forecasts for the holdout days, so the online window is full from the first day."""
        for i, d in enumerate(self.hold_dates):
            self.raw_hist[d] = (lgp[i], qp[i], lgn[i], qn[i])

    def _set_calib_fit(self):
        """Calibration used when no online window is available, and the anchor the online estimate shrinks to."""
        c = dict(self.calib)
        if self.cfg["online_toward"] == "identity":
            c.update(s_lo=1.0, s_hi=1.0)
        if not self.cfg["platt"]:
            c.update(a=1.0, b=0.0)
        self.calib_holdout = dict(self.calib)              # kept for logging / the write-up
        self.calib = self.calib_fit = c

    def _fit_calibration(self, lg, q, days):
        act = np.stack([d["active"] for d in days])
        yf = np.stack([d["y_fire"] for d in days])
        yr = np.stack([d["y_ret"] for d in days])
        return calibrate(lg, q, act, yf, yr)

    def _apply(self, lg, q, c=None):
        c = c or self.calib
        p = 1 / (1 + np.exp(-(c["a"] * lg + c["b"])))
        q10 = q[..., 1] - c["s_lo"] * (q[..., 1] - q[..., 0])
        q90 = q[..., 1] + c["s_hi"] * (q[..., 2] - q[..., 1])
        return np.clip(p, 0.001, 0.999), np.stack([q10, q[..., 1], q90], -1)

    def _online(self, sessions, t, tm):
        """Daily adaptation from the last `online_window` complete sessions (s <= t-2) with a stored raw forecast.
        Outcomes come from the trades visible today, so nothing is used before it is known.

        1. blend weights w_fire, w_quant in [0, 1]: how much of the network's correction to apply, chosen by
           log-loss / pinball over the window (prior + w * (network - prior));
        2. quantile half-width factors re-fitted on the blended window forecasts, shrunk toward the anchor.
        Returns (w_fire, w_quant, calibration dict).
        """
        c = self.cfg
        lo, hi = max(t - 1 - c["online_window"], 0), t - 1
        rows = [(s, self.raw_hist[sessions[s]]) for s in range(lo, hi) if sessions[s] in self.raw_hist]
        default_w = 1.0 if (self.nets and not c["blend"]) else (0.5 if self.nets else 0.0)
        if len(rows) < 10:
            return default_w, default_w, self.calib_fit
        LP, QP, LN, QN = (np.stack([r[k] for _, r in rows]) for k in range(4))
        ss = [s for s, _ in rows]
        act = self.fb.active[:, ss].T > 0
        F, R = tm.fired[:, ss].T, tm.ret[:, ss].T
        wf = wq = 1.0 if self.nets else 0.0
        if self.nets and c["blend"]:
            grid = np.linspace(0, 1, 11)
            mf = act & (F > 0)

            def logloss(g):
                pr = np.clip(1 / (1 + np.exp(-(LP + g * (LN - LP)))), 1e-4, 1 - 1e-4)
                return -np.mean((F * np.log(pr) + (1 - F) * np.log(1 - pr))[act])

            def pin(g):
                qq = np.sort((QP + g * (QN - QP))[mf], -1)
                y = R[mf]
                return np.mean([np.mean(np.maximum(tau * (y - qq[:, k]), (tau - 1) * (y - qq[:, k])))
                                for k, tau in enumerate((0.1, 0.5, 0.9))])

            wf = float(grid[np.argmin([logloss(g) for g in grid])])
            wq = float(grid[np.argmin([pin(g) for g in grid])])
        if not (c["online"] and c["calibrate"]):
            return wf, wq, self.calib_fit
        QB = QP + wq * (QN - QP)
        win = calibrate(LP + wf * (LN - LP), QB, act, F, R, a_fixed=self.calib_fit["a"])
        n = float((act & (F > 0)).sum())
        w = n / (n + c["online_n0"])
        out = {k: (1 - w) * self.calib_fit[k] + w * win[k] for k in self.calib_fit}
        if not c["platt"]:
            out.update(a=1.0, b=0.0)
        return wf, wq, out

    # ------------------------------------------------------------------------------------------- predict
    def _update_market(self, market, sessions_before):
        last = self.mkt_daily.index.max()
        if len(sessions_before) and (pd.isna(last) or sessions_before[-1] > last):
            ctx = sessions_before[max(0, len(sessions_before) - 30)]
            sub = {k: v[v.index >= ctx] for k, v in market.items() if k != "expiry_calendar"}
            new = market_daily(sub)
            new = new[new.index > last] if not pd.isna(last) else new
            self.mkt_daily = pd.concat([self.mkt_daily, new]).sort_index()
            self.mkt_daily = self.mkt_daily[~self.mkt_daily.index.duplicated(keep="last")]

    def predict(self, day, trades, market):
        day = pd.Timestamp(day).normalize()
        before = pd.DatetimeIndex(market["nifty"].index.normalize().unique()).sort_values()
        before = before[before < day]
        self._update_market(market, before)
        sessions = before.append(pd.DatetimeIndex([day]))
        self.fb.set_sessions(sessions, self.mkt_daily)
        t = len(sessions) - 1
        tm = TradeMatrices.from_visible(trades, self.fb.algo_index, sessions)
        f = self._finish(self.fb.build(t, tm))
        lgp, qp = (x[0] for x in self._prior_outputs([f]))
        if self.cfg["mode"] == "prior" or not self.nets:
            lgn, qn = lgp, qp
        else:
            lgn, qn = (x[0] for x in self._net_outputs(self.nets, [f]))
        self.raw_hist[day] = (lgp, qp, lgn, qn)
        wf, wq, c = self._online(sessions, t, tm)
        self.last_weights = (wf, wq)
        if os.environ.get("MODEL_DUMP"):                  # experiments only: raw outputs for later analysis
            import pickle
            self.weight_log = getattr(self, "weight_log", {})
            self.weight_log[day] = (wf, wq, c)
            with open(os.environ["MODEL_DUMP"], "wb") as fh:
                pickle.dump({"raw4": self.raw_hist, "calib_fit": self.calib_fit, "weights": self.weight_log,
                             "algos": list(self.algos.algo)}, fh)
        p, q = self._apply(lgp + wf * (lgn - lgp), qp + wq * (qn - qp), c)
        act = f["active"]
        p = np.where(act, p, 0.01)
        return pd.DataFrame({"algo": self.algos.algo, "p_fire": p, "q10": q[:, 0], "q50": q[:, 1], "q90": q[:, 2]})


def calibrate(lg, q, act, yf, yr, a_fixed=None):
    """Platt scaling for p_fire and pinball-optimal scaling of the lower / upper quantile half-widths.

    lg, yf, yr, act: (days, A); q: (days, A, 3). With a_fixed, only the Platt intercept is re-estimated.
    """
    x, y = lg[act], yf[act]
    if a_fixed is None:
        from sklearn.linear_model import LogisticRegression
        m = LogisticRegression(C=1e4).fit(x[:, None], y)
        a, b = float(m.coef_[0, 0]), float(m.intercept_[0])
    else:
        a, b = a_fixed, 0.0
        for _ in range(25):                          # Newton steps on the intercept
            p = 1 / (1 + np.exp(-(a * x + b)))
            g, h = (p - y).sum(), (p * (1 - p)).sum() + 1e-6
            b -= g / h
    mf = act & (yf > 0)
    qq, r = q[mf], yr[mf]
    if len(r) < 30:
        return {"a": a, "b": b, "s_lo": 1.0, "s_hi": 1.0}

    def pin(qv, tau):
        e = r - qv
        return np.mean(np.maximum(tau * e, (tau - 1) * e))

    grid = np.linspace(0.5, 1.8, 53)
    s_lo = grid[np.argmin([pin(qq[:, 1] - s * (qq[:, 1] - qq[:, 0]), 0.1) for s in grid])]
    s_hi = grid[np.argmin([pin(qq[:, 1] + s * (qq[:, 2] - qq[:, 1]), 0.9) for s in grid])]
    return {"a": a, "b": float(b), "s_lo": float(s_lo), "s_hi": float(s_hi)}
