"""REPLAY evaluator: a policy's quotes are replayed against REAL 1-second books and REAL trade prints of a held-out day.
It is used only to evaluate policies (never to generate training data).  Optimistic by construction (no queue position,
no size check, no market impact); read results as a relative comparison between policies on the same episodes.

Conventions:
 * Decision at tick k sees data <= tick k.  Orders rest over (t_k, t_k+1] and fill against real trades in bin k.
 * Quotes (bps of mid_k): pr = mid*(1 - s*delta/1e4), s = sign(inventory) (sign(0)=0), delta = A1*max_bias,
   spread = A2*max_spread; bid/ask = pr -/+ mid*spread/2e4.  (max_bias, max_spread) per coin come from a scales json.
 * Fill: a bid fills (1 lot) at ITS price if the lowest SELL-aggressor print in the bin <= bid; ask likewise with BUY prints.
   Marketable quotes (bid >= best ask / ask <= best bid) execute at the touch.  <=1 fill per side per second.
 * Inventory cap omega lots.  Reward = Guo Eq.12-16 (guo_reward); fee_bps charged on filled notional (negative = rebate).
 * On the last tick remaining inventory is liquidated at the touch of tick k+1 (cost added to dPnL).
"""
from dataclasses import dataclass
import numpy as np
from .market import LOT, COINS, T_EP, IDX_RV5, build_obs


@dataclass
class ReplayCfg:
    max_bps: dict            # coin -> (max_bias, max_spread) in bps
    omega: int = 10
    eta: float = 0.5
    zeta: float = 0.01
    fee_bps: float = 0.0
    T: int = T_EP

    def mb(self, coin):
        return self.max_bps[coin]


def guo_reward(dpnl_usd, tp_usd, inv1_lots, mid0, lot, eta=0.5, zeta=0.01):
    """Guo Eq.12-16 with DP, TP in bps of one lot's notional and IP = zeta*inv^2 (lots).  Shared by the dataset builder and replay."""
    sc = 1e4 / (lot * mid0)
    dP = dpnl_usd * sc; TP = tp_usd * sc
    DP = dP - np.maximum(0, eta * dP)
    IP = zeta * np.asarray(inv1_lots) ** 2
    return DP, TP, IP


def quotes(mid, inv, a1, a2, max_bias, max_spread):
    s = np.sign(inv)
    pr = mid * (1 - s * a1 * max_bias / 1e4)
    hs = mid * a2 * max_spread / 2e4
    return pr - hs, pr + hs


def step_fills(bid_q, ask_q, inv, tmin, tmax, bid_t, ask_t, omega):
    allow_b = inv < omega
    allow_a = inv > -omega
    mkt_b = allow_b & (bid_q >= ask_t)
    mkt_a = allow_a & (ask_q <= bid_t)
    pas_b = allow_b & ~mkt_b & (tmin <= bid_q)
    pas_a = allow_a & ~mkt_a & (tmax >= ask_q)
    fb = mkt_b | pas_b; fa = mkt_a | pas_a
    bpx = np.where(mkt_b, ask_t, bid_q); apx = np.where(mkt_a, bid_t, ask_q)
    return fb, fa, bpx, apx


def rollout(md, starts, policy, cfg, keep=True, inv0=None, emb=False):
    """policy(obs (B,D), ctx dict) -> (B,2) in [0,1].  Episodes are independent (start inv inv0 or 0, value 0)."""
    coin = md.coin; lot = LOT[coin]; mb, ms = cfg.mb(coin)
    B = len(starts); T = cfg.T
    inv = np.zeros(B) if inv0 is None else np.asarray(inv0, float).copy()
    out_inv0 = inv.copy()
    out = {k: np.zeros((B, T), np.float32) for k in ('a1', 'a2', 'rew', 'dp', 'tp', 'ip', 'pnl_usd', 'inv_end', 'nfill', 'spread_bps_q')}
    out['term'] = np.zeros((B, T), np.float32); out['term'][:, -1] = 1
    obs_all = None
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
        DP, TP, IP = guo_reward(dp_usd, tp_usd, inv1, m0, lot, cfg.eta, cfg.zeta)
        out['a1'][:, j], out['a2'][:, j] = a[:, 0], a[:, 1]
        out['rew'][:, j] = DP + TP - IP; out['dp'][:, j] = DP; out['tp'][:, j] = TP; out['ip'][:, j] = IP
        out['pnl_usd'][:, j] = dp_usd; out['inv_end'][:, j] = inv1; out['nfill'][:, j] = fb.astype(int) + fa.astype(int)
        out['spread_bps_q'][:, j] = (aq - bq) / m0 * 1e4
        inv = inv1
    out['inv0'] = out_inv0
    if keep:
        out['obs'] = obs_all
    return out
