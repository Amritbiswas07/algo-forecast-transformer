"""Leak-safe feature construction shared by fit() and predict().

Design rule: every feature for target day D is computed from
  * trades with exit_time < D 08:45 (exactly what the harness passes to predict),
  * market bars before D,
  * the expiry calendar.
Training reconstructs that same view for every past day (`TradeMatrices.visible_at`), and prediction builds it
from the trades it is handed (`TradeMatrices.from_visible`). Both feed the same `DayFeatures.build`, so the model
is trained on exactly the information it will have at 08:45, overnight censoring included.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CUT = pd.Timedelta(hours=8, minutes=45)
N_DTE = 6                      # dte_sessions buckets 0..5 (5 = "5 or more")
CATS = ["credit_spread", "option_buying", "straddle", "strangle"]
UNDS = ["NIFTY", "SENSEX"]


# ----------------------------------------------------------------------------------------------- calendar
class Calendar:
    """Per-underlying expiry features for any date, with a fallback for dates missing from the calendar."""

    def __init__(self, cal: pd.DataFrame):
        cal = cal.copy()
        cal["date"] = pd.to_datetime(cal["date"]).dt.normalize()
        self.tab = {u: g.set_index("date").sort_index() for u, g in cal.groupby("underlying")}
        self.rows = {u: {d: (min(int(r.dte_sessions), N_DTE - 1), float(r.dte_days) / 7.0, float(r.is_expiry_day),
                             float(r.next_is_monthly)) for d, r in t.iterrows()} for u, t in self.tab.items()}
        self.n_fallback = 0
        # Session dates published in advance (NIFTY rows). Used for "days to next session".
        self.sessions = pd.DatetimeIndex(sorted(self.tab["NIFTY"].index.unique()))

    def row(self, und: str, day: pd.Timestamp) -> tuple[int, float, float, float]:
        """(dte_bucket, dte_days/7, is_expiry, next_is_monthly)."""
        r = self.rows[und].get(day)
        if r is not None:
            return r
        # Fallback (date beyond the calendar we were given): assume expiries keep the weekday of the last known one.
        self.n_fallback += 1
        t = self.tab[und]
        last = t.next_expiry.max()
        wd = pd.Timestamp(last).dayofweek
        nxt = day + pd.Timedelta(days=(wd - day.dayofweek) % 7)
        dte_s = int(np.busday_count(day.date(), nxt.date()))
        return min(dte_s, N_DTE - 1), (nxt - day).days / 7.0, float(dte_s == 0), 0.0

    def gap_next(self, day: pd.Timestamp) -> float:
        """Calendar days from `day` to the next published session (overnight/weekend holding risk)."""
        i = self.sessions.searchsorted(day, side="right")
        if i < len(self.sessions):
            return float((self.sessions[i] - day).days)
        return 3.0 if day.dayofweek == 4 else 1.0


# ----------------------------------------------------------------------------------------------- market
MKT_COLS = None  # filled by market_daily


def market_daily(market: dict) -> pd.DataFrame:
    """One row per session date, built only from that session's bars and earlier ones."""
    out = {}
    for name in ("nifty", "sensex", "india_vix"):
        x = market[name]
        if len(x) == 0:
            continue
        d = x.index.normalize()
        lc = np.log(x["close"].astype(float))
        g = x.groupby(d)
        o, c = g["open"].first().astype(float), g["close"].last().astype(float)
        h, lo = g["high"].max().astype(float), g["low"].min().astype(float)
        n = g.size()
        r1 = lc.diff()
        r1[d != pd.Index(d).to_series().shift(1).to_numpy()] = np.nan      # drop overnight jumps from 1-min returns
        rv = np.sqrt((r1 ** 2).groupby(d).sum())
        pos_end = g.cumcount(ascending=False)
        pos_start = g.cumcount()
        c60 = x["close"][pos_end.to_numpy() == 60].astype(float)
        c60.index = c60.index.normalize()
        c30 = x["close"][pos_start.to_numpy() == 30].astype(float)
        c30.index = c30.index.normalize()
        prev_c = c.shift(1)
        p = name[:3]
        if name == "india_vix":
            out[f"{p}_lvl"] = np.log(c)
            out[f"{p}_chg"] = np.log(c / prev_c)
            out[f"{p}_rng"] = np.log(h / lo)
            out[f"{p}_z20"] = np.log(c) - np.log(c).rolling(20, min_periods=5).mean()
        else:
            out[f"{p}_cc"] = np.log(c / prev_c)
            out[f"{p}_gap"] = np.log(o / prev_c)
            out[f"{p}_oc"] = np.log(c / o)
            out[f"{p}_rng"] = np.log(h / lo)
            out[f"{p}_rv"] = rv
            out[f"{p}_l60"] = np.log(c / c60.reindex(c.index))
            out[f"{p}_f30"] = np.log(c30.reindex(c.index) / o)
            out[f"{p}_rv5"] = rv.rolling(5, min_periods=2).mean()
            out[f"{p}_r5"] = np.log(c / c.shift(5))
            out[f"{p}_r20"] = np.log(c / c.shift(20))
            if name == "nifty":
                out["nbars"] = n / 375.0
    df = pd.DataFrame(out).sort_index()
    return df.replace([np.inf, -np.inf], np.nan)


# ----------------------------------------------------------------------------------------------- trades
class TradeMatrices:
    """Per (algo, session) aggregates of the positions VISIBLE at a given cut-off.

    fired[a, s]  1 if any visible position was entered on session s
    ret[a, s]    sum of visible ret_pct entered on s
    npos[a, s]   number of visible positions entered on s
    onite_share[a]  share of the algo's visible positions that were held overnight (style feature)
    """

    def __init__(self, fired, ret, npos, onite_share):
        self.fired, self.ret, self.npos, self.onite_share = fired, ret, npos, onite_share

    @staticmethod
    def _agg(a_idx, s_idx, ret, onite, A, S):
        fired = np.zeros((A, S), np.float32)
        r = np.zeros((A, S), np.float32)
        npos = np.zeros((A, S), np.float32)
        ok = (s_idx >= 0) & (s_idx < S)
        a_idx, s_idx, ret, onite = a_idx[ok], s_idx[ok], ret[ok], onite[ok]
        np.add.at(r, (a_idx, s_idx), ret)
        np.add.at(npos, (a_idx, s_idx), 1.0)
        fired[npos > 0] = 1.0
        cnt = np.bincount(a_idx, minlength=A).astype(float)
        on = np.bincount(a_idx, weights=onite.astype(float), minlength=A)
        share = np.where(cnt > 0, on / np.maximum(cnt, 1), 0.3).astype(np.float32)
        return TradeMatrices(fired, r, npos, share)

    @classmethod
    def from_visible(cls, trades: pd.DataFrame, algo_index: dict, sessions: pd.DatetimeIndex):
        """Prediction path: `trades` is already filtered by the harness."""
        A, S = len(algo_index), len(sessions)
        a_idx = trades["algo"].map(algo_index).to_numpy()
        keep = ~pd.isna(a_idx)
        t = trades[keep]
        a_idx = a_idx[keep].astype(int)
        ed = t["entry_time"].dt.normalize().to_numpy()
        s_idx = sessions.get_indexer(ed)
        onite = (t["exit_time"].dt.normalize() > t["entry_time"].dt.normalize()).to_numpy()
        return cls._agg(a_idx, s_idx, t["ret_pct"].to_numpy(np.float32), onite, A, S)


class TrainingTradeIndex:
    """Fast reconstruction of `TradeMatrices.from_visible(trades[exit < D 08:45])` for every past day D."""

    def __init__(self, trades: pd.DataFrame, algo_index: dict, sessions: pd.DatetimeIndex):
        self.A, self.S = len(algo_index), len(sessions)
        a = trades["algo"].map(algo_index)
        t = trades[a.notna()]
        self.a_idx = a[a.notna()].astype(int).to_numpy()
        self.s_idx = sessions.get_indexer(t["entry_time"].dt.normalize().to_numpy())
        cuts = (sessions + CUT).to_numpy()
        # vis[i] = first session index whose 08:45 cut is after this position's exit (position visible from then on)
        self.vis = np.searchsorted(cuts, t["exit_time"].to_numpy(), side="right")
        self.ret = t["ret_pct"].to_numpy(np.float32)
        self.onite = (t["exit_time"].dt.normalize() > t["entry_time"].dt.normalize()).to_numpy()
        self.labels_fired, self.labels_ret = self._full()

    def _full(self):
        m = TradeMatrices._agg(self.a_idx, self.s_idx, self.ret, self.onite, self.A, self.S)
        return m.fired, m.ret

    def visible_at(self, t: int) -> TradeMatrices:
        """Matrices over sessions [0, t) as seen at session t's 08:45 cut."""
        k = self.vis <= t
        return TradeMatrices._agg(self.a_idx[k], self.s_idx[k], self.ret[k], self.onite[k], self.A, t)


# ----------------------------------------------------------------------------------------------- priors
def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fire_prior(fired, active, dte, cat, t, half_life=40.0, kappa=2.0, m_algo=20.0, m_cat=50.0):
    """Empirical-Bayes P(fire | algo, dte bucket), using complete sessions s <= t-2 only.

    Hierarchy: category x dte rate -> algo rate (shifted by the category's dte profile on the logit scale)
    -> algo x dte cell, each level shrunk toward the one above. Recent sessions weigh more (half-life).
    Returns an (A, N_DTE) matrix of probabilities.
    """
    A = fired.shape[0]
    hi = max(t - 1, 0)                                       # sessions [0, t-2]
    if hi == 0:
        return np.full((A, N_DTE), 0.25)
    age = (t - np.arange(hi)).astype(float)
    w = 0.5 ** (age / half_life)
    act = active[:, :hi] * w[None, :]
    oh = np.eye(N_DTE, dtype=np.float32)[dte[:, :hi]]       # A, hi, N_DTE
    n_ad = np.einsum("as,asd->ad", act, oh)
    k_ad = np.einsum("as,asd->ad", act * fired[:, :hi], oh)
    n_a, k_a = n_ad.sum(1), k_ad.sum(1)
    C = int(cat.max()) + 1
    cat_oh = np.eye(C)[cat]                                  # A, C
    n_cd, k_cd = cat_oh.T @ n_ad, cat_oh.T @ k_ad            # C, N_DTE
    n_c, k_c = n_cd.sum(1), k_cd.sum(1)
    r_c = (k_c + 1.0) / (n_c + 4.0)
    r_cd = (k_cd + m_cat * r_c[:, None]) / (n_cd + m_cat)
    r_a = (k_a + m_algo * r_c[cat]) / (n_a + m_algo)
    p0 = 1 / (1 + np.exp(-(_logit(r_a)[:, None] + _logit(r_cd[cat]) - _logit(r_c[cat])[:, None])))
    return (k_ad + kappa * p0) / (n_ad + kappa)


def _quantiles_one_window(F, R, cat, window, n0):
    A = F.shape[0]
    per = [R[a, F[a]][-window:] for a in range(A)]
    n = np.array([len(r) for r in per], np.float32)
    C = int(cat.max()) + 1
    cq = np.zeros((C, 3))
    for c in range(C):
        pool = np.concatenate([per[a] for a in range(A) if cat[a] == c] or [np.zeros(1)])
        cq[c] = np.quantile(pool, [0.1, 0.5, 0.9]) if len(pool) >= 5 else [-2.0, 0.0, 2.0]
    out = np.zeros((A, 3), np.float32)
    for a in range(A):
        qa = np.quantile(per[a], [0.1, 0.5, 0.9]) if n[a] >= 3 else cq[cat[a]]
        out[a] = (n[a] * qa + n0 * cq[cat[a]]) / (n[a] + n0)
    return out, n


def quantile_prior(fired, ret, cat, t, windows=(30, 120), n0=5.0):
    """Per-algo 10/50/90 % quantiles of past daily returns (complete sessions s <= t-2), shrunk toward the
    category's pooled quantiles when the algo has few observations. The forecasts from a short (recent regime)
    and a long (stable) lookback are averaged quantile by quantile, which beat either window alone on fold A."""
    hi = max(t - 1, 0)
    F, R = fired[:, :hi] > 0, ret[:, :hi]
    outs = [_quantiles_one_window(F, R, cat, w, n0) for w in windows]
    q = np.mean([o[0] for o in outs], 0)
    return np.sort(q, axis=1).astype(np.float32), outs[-1][1]


# ----------------------------------------------------------------------------------------------- per-day tensors
class DayFeatures:
    """Builds the model inputs for every algo on one target day.

    Tokens per algo: L history tokens (sessions t-L .. t-1) + 1 query token (day t).
    """

    H_NUM = ["valid", "fired", "ret", "npos", "is_exp", "monthly", "dte_days", "lag1"]
    Q_NUM = ["prior_logit", "p10", "p50", "p90", "spread", "lag1_fired", "rate5", "rate20", "rate60",
             "scale20", "log_nfired", "since_fire", "age", "onite", "is_exp", "monthly", "dte_days",
             "gap_prev", "gap_next", "weekend", "prior_dte_range", "scale_ratio", "cat_disp", "cat_act"]

    def __init__(self, algos: pd.DataFrame, calendar: Calendar, L: int = 40, prior_kw=None, qprior_kw=None):
        self.algos = algos.reset_index(drop=True)
        self.A, self.L = len(algos), L
        self.algo_index = {a: i for i, a in enumerate(self.algos.algo)}
        self.cat = self.algos.category.map({c: i for i, c in enumerate(CATS)}).to_numpy()
        self.und = self.algos.underlying.map({u: i for i, u in enumerate(UNDS)}).to_numpy()
        self.first = pd.to_datetime(self.algos.first_trade).dt.normalize().to_numpy()
        self.cal = calendar
        self.prior_kw = prior_kw or {}
        self.qprior_kw = qprior_kw or {}

    # session-level arrays, rebuilt whenever the session list grows
    def set_sessions(self, sessions: pd.DatetimeIndex, mkt: pd.DataFrame):
        self.sessions = sessions
        S = len(sessions)
        rows = {u: [self.cal.row(u, d) for d in sessions] for u in UNDS}
        cal_arr = {u: np.array(rows[u], dtype=np.float32) for u in UNDS}      # S, 4
        self.dte = np.stack([cal_arr[UNDS[u]][:, 0] for u in self.und]).astype(int)           # A, S
        self.calf = np.stack([cal_arr[UNDS[u]][:, 1:] for u in self.und])                    # A, S, 3
        self.active = (sessions.to_numpy()[None, :] >= self.first[:, None]).astype(np.float32)  # A, S
        self.first_idx = np.searchsorted(sessions.to_numpy(), self.first)
        m = mkt.reindex(sessions)
        self.mkt = m.to_numpy(np.float32)                                                   # S, M (raw)
        self.mkt_cols = list(m.columns)

    def build(self, t: int, tm: TradeMatrices) -> dict:
        """Inputs for target session index t from matrices visible at t (columns [0, t))."""
        A, L = self.A, self.L
        F, R, N = tm.fired, tm.ret, tm.npos
        lags = np.arange(L, 0, -1)                    # L .. 1
        s = t - lags
        ok = s >= 0
        sc = np.clip(s, 0, None)
        valid = (ok[None, :] & (sc[None, :] >= self.first_idx[:, None])).astype(np.float32)
        h_num = np.zeros((A, L, len(self.H_NUM)), np.float32)
        h_num[..., 0] = valid
        h_num[..., 1] = F[:, sc] * valid
        h_num[..., 2] = np.clip(R[:, sc] / 4.0, -5, 5) * valid
        h_num[..., 3] = N[:, sc] * valid
        h_num[..., 4:7] = self.calf[:, sc, :][:, :, [1, 2, 0]] * valid[..., None]
        h_num[..., 7] = (lags == 1)[None, :]
        h_dte = self.dte[:, sc]
        h_mkt = self.mkt[sc] * ok[:, None]

        prior = fire_prior(F, self.active, self.dte, self.cat, t, **self.prior_kw)          # A, N_DTE
        dte_t = self.dte[:, t]
        p_fire = prior[np.arange(A), dte_t]
        q, nq = quantile_prior(F, R, self.cat, t, **self.qprior_kw)

        def rate(k):                                  # complete sessions [t-1-k, t-2]
            lo, hi = max(t - 1 - k, 0), max(t - 1, 0)
            a = self.active[:, lo:hi]
            return (F[:, lo:hi] * a).sum(1) / np.maximum(a.sum(1), 1)

        hi = max(t - 1, 0)
        Fc, Rc = F[:, :hi] > 0, R[:, :hi]
        scale = np.array([np.abs(Rc[a, Fc[a]][-20:]).mean() if Fc[a].any() else 2.0 for a in range(A)], np.float32)
        last = np.array([np.flatnonzero(Fc[a])[-1] if Fc[a].any() else -999 for a in range(A)])
        since = np.clip((hi - 1 - last) / 20.0, 0, 3)
        long_scale = np.array([np.abs(Rc[a, Fc[a]][-120:]).mean() if Fc[a].any() else 2.0 for a in range(A)], np.float32)
        # category-level regime: recent (20 sessions) vs longer-run (250) dispersion and activity
        C = int(self.cat.max()) + 1
        cat_disp, cat_act = np.zeros(C, np.float32), np.zeros(C, np.float32)
        for c in range(C):
            m = self.cat == c
            def disp(k):
                blk_f, blk_r = Fc[m, max(hi - k, 0):hi], Rc[m, max(hi - k, 0):hi]
                return np.abs(blk_r[blk_f]).mean() if blk_f.any() else np.nan
            def act(k):
                a_ = self.active[m, max(hi - k, 0):hi]
                return (Fc[m, max(hi - k, 0):hi] * a_).sum() / max(a_.sum(), 1) + 1e-3
            d20, d250 = disp(20), disp(250)
            cat_disp[c] = np.log(d20 / d250) if np.isfinite(d20) and np.isfinite(d250) and d250 > 0 else 0.0
            cat_act[c] = np.log(act(10) / act(120))
        day = self.sessions[t]
        prev_gap = float((day - self.sessions[t - 1]).days) if t > 0 else 1.0
        q_num = np.stack([
            _logit(p_fire), q[:, 0] / 4, q[:, 1] / 4, q[:, 2] / 4, (q[:, 2] - q[:, 0]) / 8,
            F[:, t - 1] if t > 0 else np.zeros(A), rate(5), rate(20), rate(60),
            scale / 4, np.log1p(nq), since, np.clip((t - self.first_idx) / 250.0, 0, 2), tm.onite_share,
            self.calf[:, t, 1], self.calf[:, t, 2], self.calf[:, t, 0],
            np.full(A, prev_gap / 3.0), np.full(A, self.cal.gap_next(day) / 3.0),
            np.full(A, float(day.dayofweek >= 5)), _logit(prior.max(1)) - _logit(prior.min(1)),
            np.clip(np.log((scale + 0.1) / (long_scale + 0.1)), -2, 2), cat_disp[self.cat], np.clip(cat_act[self.cat], -2, 2),
        ], 1).astype(np.float32)
        return {
            "h_num": h_num, "h_dte": h_dte.astype(np.int64), "h_mkt": h_mkt.astype(np.float32),
            "q_num": q_num, "q_dte": dte_t.astype(np.int64),
            "active": self.active[:, t].astype(bool),
            "prior_p": p_fire.astype(np.float32), "prior_q": q.astype(np.float32),
        }
