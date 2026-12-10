"""Axial transformer over a (algo x time) grid of tokens.

Input grid for one target day: 144 algos x (L history tokens + 1 query token).
Each block alternates
  * temporal attention   - an algo's tokens attend to each other (its own recent cadence and returns), and
  * cross-sectional attention - each algo's query ("today") token attends to every other active algo's
    (near-duplicate variants share evidence; a common "busy / quiet" day factor can be learned).
Heads read the query token and output CORRECTIONS to an empirical-Bayes prior:
  * fire logit = logit(prior) + delta                                   (delta's layer is zero-initialised)
  * quantiles  = prior quantiles with a shifted centre and rescaled lower / upper half-widths, which keeps
                 q10 <= q50 <= q90 by construction.
At initialisation the network therefore reproduces the prior exactly, and training can only move away from it
where the data supports a change.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as Fn

from features import N_DTE


class Attention(nn.Module):
    """Multi-head self-attention on scaled_dot_product_attention with a key-padding mask."""

    def __init__(self, d, heads, drop):
        super().__init__()
        self.h, self.drop = heads, drop
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x, pad):                       # x: N, T, d   pad: N, T (True = ignore as key)
        N, T, d = x.shape
        q, k, v = self.qkv(x).reshape(N, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        o = Fn.scaled_dot_product_attention(q, k, v, attn_mask=(~pad)[:, None, None, :],
                                            dropout_p=self.drop if self.training else 0.0)
        return self.out(o.transpose(1, 2).reshape(N, T, d))


class AxialBlock(nn.Module):
    """Temporal attention over each algo's tokens, then cross-sectional attention across algos.

    Cross-sectional attention runs on the query tokens (the "today" summary of each algo): after temporal
    attention they carry the algo's history, and attending across 144 algos at all 41 positions cost ~30x more
    for no measurable gain in a pilot run.
    """

    def __init__(self, d, heads, drop, cross=True):
        super().__init__()
        self.cross = cross
        self.ln_t = nn.LayerNorm(d)
        self.att_t = Attention(d, heads, drop)
        if cross:
            self.ln_c = nn.LayerNorm(d)
            self.att_c = Attention(d, heads, drop)
        self.ln_f = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x, t_pad, a_pad):
        # x: B, A, T, d   t_pad: B*A, T (True = ignore)   a_pad: B, A (True = inactive algo)
        B, A, T, d = x.shape
        y = self.att_t(self.ln_t(x).reshape(B * A, T, d), t_pad)
        x = x + self.drop(y.reshape(B, A, T, d))
        if self.cross:
            qtok = x[:, :, -1]
            y = self.att_c(self.ln_c(qtok), a_pad)
            x = torch.cat([x[:, :, :-1], (qtok + self.drop(y))[:, :, None]], 2)
        return x + self.drop(self.ff(self.ln_f(x)))


class AlgoTransformer(nn.Module):
    def __init__(self, n_algos, n_cats, n_unds, h_num, q_num, n_mkt, L, d=64, heads=4, layers=2, drop=0.15,
                 cross=True, use_prior=True, algo_emb=True, qhead="full"):
        super().__init__()
        self.use_prior = use_prior
        self.qhead = qhead                                # "full": shift + two widths; "scale": one width factor
        self.algo = nn.Embedding(n_algos, d) if algo_emb else None
        self.cat = nn.Embedding(n_cats, d)
        self.und = nn.Embedding(n_unds, d)
        self.dte = nn.Embedding(N_DTE, d)
        self.pos = nn.Embedding(L + 1, d)                 # lag position; index L = query token
        self.h_in = nn.Linear(h_num, d)
        self.m_in = nn.Linear(n_mkt, d)
        self.q_in = nn.Linear(q_num, d)
        self.emb_drop = nn.Dropout(drop)
        self.blocks = nn.ModuleList([AxialBlock(d, heads, drop, cross) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head_fire = nn.Linear(d, 1)
        self.head_q = nn.Linear(d, 3)
        for h in (self.head_fire, self.head_q):         # start exactly at the prior
            nn.init.zeros_(h.weight)
            nn.init.zeros_(h.bias)
        self.L = L

    def forward(self, b):
        # b: dict of tensors with leading dims (B, A, ...)
        B, A, L, _ = b["h_num"].shape
        static = self.cat(b["cat"]) + self.und(b["und"])
        if self.algo is not None:
            static = static + self.emb_drop(self.algo(b["algo"]))
        pos = self.pos(torch.arange(L + 1, device=static.device))
        h = self.h_in(b["h_num"]) + self.dte(b["h_dte"]) + self.m_in(b["h_mkt"])[:, None] + pos[:L]
        q = self.q_in(b["q_num"]) + self.dte(b["q_dte"]) + pos[L]
        x = torch.cat([h, q[:, :, None]], 2) + static[:, :, None]          # B, A, L+1, d
        x = self.emb_drop(x)
        t_pad = torch.cat([b["h_num"][..., 0] < 0.5, torch.zeros(B, A, 1, dtype=torch.bool, device=x.device)], 2)
        t_pad = t_pad.reshape(B * A, L + 1)
        a_pad = ~b["active"]
        for blk in self.blocks:
            x = blk(x, t_pad, a_pad)
        z = self.ln(x[:, :, -1])                          # query tokens: B, A, d
        delta = self.head_fire(z).squeeze(-1)
        u = self.head_q(z)
        pq = b["prior_q"]                                 # B, A, 3 (sorted)
        if self.use_prior:
            logit = torch.logit(b["prior_p"].clamp(1e-4, 1 - 1e-4)) + delta
        else:
            logit = delta + b["base_logit"]
        if self.qhead == "scale":                         # median stays at the prior; both half-widths share one factor
            g = torch.exp(2.0 * torch.tanh(u[..., 1] / 2.0))
            q50 = pq[..., 1]
            lo = (pq[..., 1] - pq[..., 0]).clamp_min(0.05) * g
            hi = (pq[..., 2] - pq[..., 1]).clamp_min(0.05) * g
        else:
            sd = (pq[..., 2] - pq[..., 0]).clamp_min(0.2) / 2.56
            q50 = pq[..., 1] + sd * u[..., 0]
            lo = (pq[..., 1] - pq[..., 0]).clamp_min(0.05) * torch.exp(2.0 * torch.tanh(u[..., 1] / 2.0))
            hi = (pq[..., 2] - pq[..., 1]).clamp_min(0.05) * torch.exp(2.0 * torch.tanh(u[..., 2] / 2.0))
        return logit, torch.stack([q50 - lo, q50, q50 + hi], -1)


def pinball(q, y, taus=(0.1, 0.5, 0.9)):
    t = torch.tensor(taus, device=q.device)
    e = y[..., None] - q
    return torch.maximum(t * e, (t - 1) * e).mean(-1)


def loss_fn(logit, q, y_fire, y_ret, mask, lam=1.0):
    m = mask.float()
    bce = (Fn.binary_cross_entropy_with_logits(logit, y_fire, reduction="none") * m).sum() / m.sum().clamp_min(1)
    mf = m * y_fire
    pin = (pinball(q, y_ret) * mf).sum() / mf.sum().clamp_min(1)
    return bce + lam * pin, bce.detach(), pin.detach()
