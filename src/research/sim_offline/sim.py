"""Vectorised Guo-style market-making fill simulator over real 1s book + real trades.

Conventions (all documented deviations/choices):
 * Decision at tick k; book/state use data <= tick k.  Orders rest over (t_k, t_k+1]: they fill against real trades
   in bin k.  Rewards use mid at tick k+1.
 * Quotes (bps of mid_k): pr = mid*(1 - s*delta/1e4), s = sign(inventory) with sign(0)=0 (flat -> no skew, A1 is
   irrelevant when flat); delta = A1*max_bias; spread = A2*max_spread; bid/ask = pr -/+ mid*spread/2e4.
 * Fill rule: bid fills fully (1 lot) at ITS price if min trade px in bin <= bid; ask if max trade px >= ask.
   Marketable (bid >= best ask_k / ask <= best bid_k) executes at that touch price.  <=1 fill per side per second.
   No queue priority, no size check, no market impact (optimistic).
 * Inventory cap omega lots: bid blocked if inv >= omega, ask blocked if inv <= -omega.
 * Reward (Guo): dP = inv*(m1-m0) + sum_fills sign*(m1-px)  [x lot, exact value change], TP = the fill term,
   DP = dP - max(0, eta*dP), IP = zeta*inv1^2 (lots), R = DP + TP - IP.  DP, TP are converted to bps of one lot's
   notional (x1e4/(lot*mid0)).  On the last tick the remaining inventory is closed at the touch of tick k+1 and the
   cost (mid1 - bid1 or ask1 - mid1 per lot) is added to dP (and terminal=1).
 * Value starts at 0; episodes may start with a given integer inventory inv0 (lots; state shows it, the terminal liquidation closes it).  fee_bps charged on filled notional (default 0 as in Guo; per fill, in bps of fill price).
"""
from dataclasses import dataclass
import numpy as np
from .market import LOT, COINS, T_EP, N_STATIC, IDX_RV5

import json as _json
from pathlib import Path as _P
# (max_bias, max_spread) in bps, derived from data by derive_max_bps.py -> experiments/sim_offline/MAX_BPS_v2.json
_J = _json.load(open(_P(__file__).resolve().parents[3] / 'experiments/sim_offline/MAX_BPS_v2.json'))['max_bps']
MAX_BPS = {c: (v['max_bias'], v['max_spread']) for c, v in _J.items()}


@dataclass
class SimCfg:
    omega: int = 10
    eta: float = 0.5
    zeta: float = 0.01
    fee_bps: float = 0.0
    T: int = T_EP
    max_bps: dict = None

    def mb(self, coin):
        return (self.max_bps or MAX_BPS)[coin]


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def build_obs(F, inv, j, coin, T=T_EP, extra=None):
    """[27 static | slog(inv_lots) | t/T | coin onehot(3)] (+ optional (B,d) embedding block `extra`)."""
    B = len(inv)
    oh = np.zeros((B, 3), np.float32); oh[:, COINS.index(coin)] = 1
    cols = [F, slog(inv).astype(np.float32)[:, None], np.full((B, 1), j / T, np.float32), oh]
    if extra is not None:
        cols.append(extra.astype(np.float32))
    return np.concatenate(cols, 1)


OBS_DIM = N_STATIC + 1 + 1 + 3


def quotes(mid, inv, a1, a2, max_bias, max_spread):
    s = np.sign(inv)
    pr = mid * (1 - s * a1 * max_bias / 1e4)
    hs = mid * a2 * max_spread / 2e4
    return pr - hs, pr + hs


def step_fills(bid_q, ask_q, inv, tmin, tmax, bid_t, ask_t, omega):
    """Returns (fb, fa, bpx, apx). Pure function of quotes, inventory, this bin's trades and the touch."""
    allow_b = inv < omega
    allow_a = inv > -omega
    mkt_b = allow_b & (bid_q >= ask_t)
    mkt_a = allow_a & (ask_q <= bid_t)
    pas_b = allow_b & ~mkt_b & (tmin <= bid_q)
    pas_a = allow_a & ~mkt_a & (tmax >= ask_q)
    fb = mkt_b | pas_b; fa = mkt_a | pas_a
    bpx = np.where(mkt_b, ask_t, bid_q); apx = np.where(mkt_a, bid_t, ask_q)
    return fb, fa, bpx, apx


def rollout(md, starts, policy, cfg=None, keep=True, inv0=None, emb=False):
    """policy(obs (B,D), ctx dict) -> (B,2) actions in [0,1].  Episodes are independent (start inv 0, value 0)."""
    cfg = cfg or SimCfg()
    coin = md.coin; lot = LOT[coin]; mb, ms = cfg.mb(coin)
    B = len(starts); T = cfg.T
    inv = np.zeros(B) if inv0 is None else np.asarray(inv0, float).copy()
    out_inv0 = inv.copy()
    out = {k: np.zeros((B, T), np.float32) for k in ('a1', 'a2', 'rew', 'dp', 'tp', 'ip', 'pnl_usd', 'inv_end', 'nfill', 'spread_bps_q')}
    out['term'] = np.zeros((B, T), np.float32); out['term'][:, -1] = 1
    if keep:
        out['obs'] = None; obs_all = None
    for j in range(T):
        k = starts + j
        F = md.F[k]
        obs = build_obs(F, inv, j, coin, T, extra=md.emb[k] if emb else None)
        if keep and obs_all is None:
            obs_all = np.zeros((B, T, obs.shape[1]), np.float32)
        if keep:
            obs_all[:, j] = obs
        ctx = dict(j=j, T=T, inv=inv, mid=md.mid[k], rv5=F[:, IDX_RV5], coin=coin, max_bias=mb, max_spread=ms)
        a = np.clip(policy(obs, ctx), 0, 1)
        m0, m1 = md.mid[k], md.mid[k + 1]
        bq, aq = quotes(m0, inv, a[:, 0], a[:, 1], mb, ms)
        fb, fa, bpx, apx = step_fills(bq, aq, inv, md.tmin[k], md.tmax[k], md.bid[k], md.ask[k], cfg.omega)
        tp_usd = (fb * (m1 - bpx) + fa * (apx - m1)) * lot
        fee = cfg.fee_bps / 1e4 * lot * (fb * bpx + fa * apx)
        dp_usd = inv * (m1 - m0) * lot + tp_usd - fee
        inv1 = inv + fb - fa
        if j == T - 1:
            liq = np.where(inv1 > 0, inv1 * (m1 - md.bid[k + 1]), -inv1 * (md.ask[k + 1] - m1)) * lot
            dp_usd = dp_usd - liq
        sc = 1e4 / (lot * m0)
        dP = dp_usd * sc; TP = tp_usd * sc
        DP = dP - np.maximum(0, cfg.eta * dP)
        IP = cfg.zeta * inv1 ** 2
        out['a1'][:, j], out['a2'][:, j] = a[:, 0], a[:, 1]
        out['rew'][:, j] = DP + TP - IP; out['dp'][:, j] = DP; out['tp'][:, j] = TP; out['ip'][:, j] = IP
        out['pnl_usd'][:, j] = dp_usd; out['inv_end'][:, j] = inv1; out['nfill'][:, j] = fb.astype(int) + fa.astype(int)
        out['spread_bps_q'][:, j] = (aq - bq) / m0 * 1e4
        inv = inv1
    out['inv0'] = out_inv0
    if keep:
        out['obs'] = obs_all
    return out
