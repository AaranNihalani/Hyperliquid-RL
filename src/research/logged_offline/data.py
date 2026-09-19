"""Load a built logged dataset and apply (at load time) the action scales, fee scenario and reward clipping."""
import json
import numpy as np
from .market import LOT, COINS
from .replay import guo_reward
from .scales import SCALE_DIR, load_scales, to_actions

FLAT_LOTS = 0.5
CLIP_SIGMA = 20.0


def derive_scales(D, pct, out_name):
    """max_bias = pct-th percentile of |reservation shift| bps and max_spread = pct-th percentile of quoted spread bps over
    the real decisions of each coin (TRAIN days only)."""
    r = D['real'] > 0; out = {}
    for ci, c in enumerate(COINS):
        m = r & (D['coin_id'] == ci)
        out[c] = dict(max_bias=round(float(np.percentile(np.abs(D['resv_bps'][m]), pct)), 4),
                      max_spread=round(float(np.percentile(D['spread_bps'][m], pct)), 4))
    SCALE_DIR.mkdir(parents=True, exist_ok=True)
    json.dump(dict(pct=pct, definition=derive_scales.__doc__, max_bps=out), open(SCALE_DIR / f'{out_name}.json', 'w'), indent=1)
    return out


def clip_fractions(D, scales):
    r = D['real'] > 0; nf = r & (np.abs(D['inv_lots']) >= FLAT_LOTS); res = {}
    for ci, c in list(enumerate(COINS)) + [(None, 'ALL')]:
        mc = (D['coin_id'] == ci) if ci is not None else np.ones(len(r), bool)
        _, a1raw, a2raw = to_actions(D['delta_bps'], D['spread_bps'], D['coin_id'], scales)
        m2 = r & mc; m1 = nf & mc
        res[c] = dict(n=int(m2.sum()), A2_clip_hi=float((a2raw[m2] > 1).mean()), A1_nonflat_clip_hi=float((a1raw[m1] > 1).mean()),
                      A1_nonflat_delta_lt0=float((a1raw[m1] < 0).mean()), flat_frac=float(1 - m1.sum() / m2.sum()))
    return res


def rewards(D, fee_bps=0.0, eta=0.5, zeta=0.01, clip_sigma=CLIP_SIGMA):
    """Per-decision Guo reward from logged components; fee_bps on filled notional (negative = rebate) reduces dPnL only.
    Rewards clipped to +-clip_sigma * (winsorised std, per coin).  Extra next-state rows get 0."""
    rew = np.zeros(len(D['real'])); comp = {}
    dp = np.zeros_like(rew); tp = np.zeros_like(rew); ip = np.zeros_like(rew)
    r = D['real'] > 0; lot = np.array([LOT[c] for c in COINS])[D['coin_id']]
    fee = fee_bps / 1e4 * D['notional_usd']
    DP, TP, IP = guo_reward(D['tr_usd'] + D['ho_usd'] - fee, D['tr_usd'], D['inv1_lots'], np.where(r, D['mid0'], 1.0), lot, eta, zeta)
    rew = np.where(r, DP + TP - IP, 0.0); info = {}
    for ci, c in enumerate(COINS):
        m = r & (D['coin_id'] == ci)
        if not m.any(): continue
        lo, hi = np.percentile(rew[m], [0.1, 99.9]); sig = float(np.clip(rew[m], lo, hi).std())
        big = m & (np.abs(rew) > clip_sigma * sig)
        rew[m] = np.clip(rew[m], -clip_sigma * sig, clip_sigma * sig)
        info[c] = dict(wins_sigma=sig, n_clipped=int(big.sum()), frac_clipped=float(big.sum() / m.sum()))
    return rew, dict(DP=np.where(r, DP, 0), TP=np.where(r, TP, 0), IP=np.where(r, IP, 0)), info


def variance_shares(rew, comp, real):
    r = real > 0; v = rew[r].var()
    return {k: float(np.cov(comp[k][r], rew[r])[0, 1] / v * (-1 if k == 'IP' else 1)) for k in comp}


def balance_mask(D, cap_frac=0.05, seed=0):
    """Row mask dropping whole chunks so that no address contributes more than cap_frac of its coin's decisions."""
    rng = np.random.default_rng(seed); keep = np.ones(len(D['real']), bool); r = D['real'] > 0
    cid = D['chunk_id']; nchunk = cid.max() + 1
    clen = np.bincount(cid[r], minlength=nchunk); caddr = np.zeros(nchunk, np.int64); caddr[cid] = D['addr_id']
    for ci in range(len(COINS)):
        ch = np.flatnonzero((clen > 0) & (caddr // 1000 == ci)); tot = clen[ch].sum(); cap = cap_frac * tot
        for _ in range(20):                                    # cap shrinks the total, so iterate to a fixed point
            tot = clen[ch].sum(); cap = cap_frac * tot; changed = False
            for a in np.unique(caddr[ch]):
                mine = ch[caddr[ch] == a]; s = clen[mine].sum()
                if s > cap:
                    order = rng.permutation(mine); cs = np.cumsum(clen[order]); drop = order[cs > cap]
                    clen[drop] = 0; changed = True
            ch = ch[clen[ch] > 0]
            if not changed: break
    dead = np.flatnonzero(clen == 0); keep = ~np.isin(cid, dead)
    return keep


def load(path, scales, emb=False, fee_bps=0.0, eta=0.5, zeta=0.01, balance=None):
    Z = np.load(path); D = {k: Z[k] for k in Z.files}
    if balance:
        m = balance_mask(D, balance); D = {k: (v[m] if getattr(v, 'ndim', 0) and len(v) == len(m) else v) for k, v in D.items()}
    obs = D['obs']
    if emb: obs = np.concatenate([obs, D['emb'].astype(np.float32)], 1)
    act, _, _ = to_actions(D['delta_bps'], D['spread_bps'], D['coin_id'], scales)
    act[D['real'] == 0] = 0.5
    rew, comp, info = rewards(D, fee_bps, eta, zeta)
    D.update(obs=obs.astype(np.float32), act=act, rew=rew, comp=comp, clip_info=info)
    return D
