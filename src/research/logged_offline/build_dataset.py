"""Logged-data (real market maker) offline dataset from episodes_v2, in the SAME 32-d state / Guo action / Guo reward
parameterisation as sim_offline.  See RESULTS.md for the conventions.

Timing (episodes_v2): row i = state at tick i (quote/inventory live AFTER events <= tick i); row i+1 carries the outcome of
the quote held during (i, i+1] (fills, trading_pnl_raw, holding_pnl_raw marked at mid_{i+1}).  Hence decision i:
  obs_i = [market F(k_i) | slog(inv_i/LOT) | j/T | coin onehot],  action_i = mapped quote at row i,
  reward_i from row i+1 (identical to sim.rollout: orders rest over (t_i, t_i+1], reward marks mid_{i+1}).
Action mapping (sim.py definition): A2 = 2*half_spread_bps/max_spread clip [0,1];
  delta = -sign(inv)*reservation_offset_bps clip [0,max_bias], A1 = delta/max_bias.
  FLAT (|inv_lots| < FLAT_LOTS=0.5): sim.py sets sign(0)=0 so A1 has no effect on quotes; the label used is
  |reservation_offset| / max_bias (magnitude of the real skew, guo_dataset convention) -- harmless to the sim.
Only two-sided ticks are decisions.  A run of consecutive decisions is cut into 300-tick chunks; every chunk (also one that
ends at a gap in two-sided quoting or at a 300 boundary) ends with an extra observation-only row (next tick's state,
dummy action, reward 0) flagged timeout=1 (truncation, NOT terminal) so d3rlpy bootstraps from the real next state.
Chunks < MIN_LEN decisions are dropped.  Ticks with k < MIN_LOOKBACK (1800 s) are not decisions (features need lookback).
"""
import argparse, json, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(REPO))
from src.research.sim_offline.market import MarketDay, LOT, COINS, T_EP, MIN_LOOKBACK, N_STATIC
from src.research.sim_offline.sim import MAX_BPS, build_obs, SimCfg

EP = REPO / 'data/processed/episodes_v2'
LABELS = REPO / 'data/processed/market_maker_candidate_labels.csv'
FLAT_LOTS, MIN_LEN = 0.5, 30
OMEGA = SimCfg.omega   # rows with |inventory| > omega lots (at row i or i+1) are not decisions (split chunks); counted in stat['n_inv_excluded']
CLIP_SIGMA = 20.0
ETA, ZETA = SimCfg.eta, SimCfg.zeta
NAMES = ['obs', 'act', 'rew', 'terminals', 'timeouts', 'dp', 'tp', 'ip', 'fill', 'inv_lots', 'real', 'delta_raw', 'a2_raw', 'coin_id', 'hour']


def addr_set(variant):
    c = pd.read_csv(LABELS)
    if variant == 'curated':
        c = c[(c.profit_tercile == 'top') & (c.lifetime_tercile == 'long')]
    return set(zip(c.address, c.coin))


def process(args):
    date, coin, variant = args
    keys = addr_set(variant); addrs = {a for a, c in keys if c == coin}
    md = MarketDay(coin, date); lot = LOT[coin]; mb, ms = MAX_BPS[coin]
    t0 = pd.Timestamp(date) + pd.Timedelta(hours=6)
    parts = []; stat = dict(n_inv_excluded=0, n_ticks=0, n_two=0, n_chunks=0, n_drop_short=0)
    for h in range(24):
        p = EP / f'{date}_{coin}_h{h:02d}_1s.parquet'
        d = pd.read_parquet(p)
        d = d[d.address.isin(addrs)]
        if not len(d): continue
        for addr, g in d.groupby('address', sort=False):
            g = g.sort_values('tick_time')
            n = len(g); stat['n_ticks'] += n
            k = ((g.tick_time.values - np.datetime64(t0)) // np.timedelta64(1, 's')).astype(np.int64)
            assert (np.diff(k) == 1).all()
            mid = g.mid.to_numpy(); inv = g.inventory.to_numpy() / lot
            two = (g.quote_state.to_numpy() == 3) & g.half_spread_bps.notna().to_numpy()
            stat['n_two'] += int(two.sum())
            kk = np.clip(k, 0, md.T - 2)
            dec = two & (k >= MIN_LOOKBACK) & (k + 1 < md.T) & md.valid[kk] & md.valid[kk + 1] & np.isfinite(mid) & (mid > 0)
            invok = np.abs(inv) <= OMEGA; invok = invok & np.append(invok[1:], False)
            stat['n_inv_excluded'] += int((dec & ~invok).sum()); dec &= invok
            dec[-1] = False                                       # need row i+1 for the outcome
            # runs
            idx = np.flatnonzero(dec)
            if not len(idx): continue
            brk = np.flatnonzero(np.diff(idx) != 1) + 1
            for run in np.split(idx, brk):
                for c0 in range(0, len(run), T_EP):
                    ch = run[c0:c0 + T_EP]
                    if len(ch) < MIN_LEN: stat['n_drop_short'] += 1; continue
                    stat['n_chunks'] += 1
                    rows = np.concatenate([ch, [ch[-1] + 1]])    # + extra observation-only row
                    L = len(ch)
                    jj = np.arange(L + 1)
                    obs = build_obs(md.F[k[rows]], inv[rows], 0, coin)
                    obs[:, N_STATIC + 1] = jj / T_EP
                    m0 = mid[ch]; sc = 1e4 / (lot * m0)
                    tr = g.trading_pnl_raw.to_numpy()[ch + 1]; ho = g.holding_pnl_raw.to_numpy()[ch + 1]
                    dP = (tr + ho) * sc; TP = tr * sc
                    DP = dP - np.maximum(0, ETA * dP)
                    IP = ZETA * inv[ch + 1] ** 2
                    fill = ((g.fill_buy_sz.to_numpy()[ch + 1] > 0) | (g.fill_sell_sz.to_numpy()[ch + 1] > 0))
                    resv = g.reservation_offset_bps.to_numpy()[ch]; half = g.half_spread_bps.to_numpy()[ch]
                    ic = inv[ch]; flat = np.abs(ic) < FLAT_LOTS
                    delta = np.where(flat, np.abs(resv), -np.sign(ic) * resv)
                    a2r = 2 * half / ms
                    def ext(x, fillv=0.0): return np.concatenate([x, [fillv]])
                    rec = dict(obs=obs.astype(np.float32),
                               act=np.column_stack([ext(np.clip(delta / mb, 0, 1), .5), ext(np.clip(a2r, 0, 1), .5)]).astype(np.float32),
                               rew=ext(DP + TP - IP), terminals=np.zeros(L + 1, np.float32), timeouts=ext(np.zeros(L), 1.0),
                               dp=ext(DP), tp=ext(TP), ip=ext(IP), fill=ext(fill.astype(float)), inv_lots=ext(ic),
                               real=ext(np.ones(L), 0.0), delta_raw=ext(delta / mb), a2_raw=ext(a2r), coin_id=np.full(L + 1, COINS.index(coin)),
                               hour=np.full(L + 1, h))
                    # flat marker for stats: encode via inv_lots
                    parts.append(rec)
    out = {k: np.concatenate([r[k] for r in parts]) for k in NAMES} if parts else None
    return (date, coin), out, stat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', choices=['curated', 'all'], required=True)
    ap.add_argument('--days', nargs='+', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    tasks = [(d, c, a.variant) for d in a.days for c in COINS]
    res = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for key, out, stat in ex.map(process, tasks):
            print(key, {k: v for k, v in stat.items()}, 0 if out is None else len(out['rew']), flush=True); res[key] = (out, stat)
    D = {k: np.concatenate([o[k] for o, _ in res.values() if o is not None]) for k in NAMES}
    # per-coin reward clipping at +-CLIP_SIGMA winsorised sigma (sigma = std of reward clipped to its p0.1..p99.9, per coin)
    rl = D['real'] > 0; D['rew_raw'] = D['rew'].copy(); clipinfo = {}
    for ci, c in enumerate(COINS):
        m = rl & (D['coin_id'] == ci)
        if not m.any(): continue
        lo, hi = np.percentile(D['rew'][m], [0.1, 99.9]); sig = float(np.clip(D['rew'][m], lo, hi).std())
        big = m & (np.abs(D['rew']) > CLIP_SIGMA * sig)
        D['rew'][m] = np.clip(D['rew'][m], -CLIP_SIGMA * sig, CLIP_SIGMA * sig)
        clipinfo[c] = dict(wins_sigma=sig, n_clipped=int(big.sum()), frac_clipped=float(big.sum() / m.sum()))
    np.savez(a.out, **D)
    # stats
    r = D['real'] > 0; rew, dp, tp, ip = (D[k][r] for k in ('rew', 'dp', 'tp', 'ip'))
    v = rew.var()
    stats = dict(variant=a.variant, days=a.days, n_rows_incl_extra=int(len(r)), n_decisions=int(r.sum()),
                 n_chunks=int((D['timeouts'] > 0).sum()), fill_frac=float(D['fill'][r].mean()),
                 reward_mean=float(rew.mean()), reward_std=float(rew.std()),
                 var_share_cov={k: float(np.cov(s, rew)[0, 1] / v * sg) for k, s, sg in (('DP', dp, 1), ('TP', tp, 1), ('IP', ip, -1))},
                 var_share_own={k: float(x.var() / (dp.var() + tp.var() + ip.var())) for k, x in (('DP', dp), ('TP', tp), ('IP', ip))},
                 per_coin={})
    inv = D['inv_lots'][r]; nf = np.abs(inv) >= FLAT_LOTS
    dl = D['delta_raw'][r]; a2 = D['a2_raw'][r]
    stats['reward_clip_20sigma'] = clipinfo; stats['n_inv_excluded_total'] = int(sum(st['n_inv_excluded'] for _, st in res.values())); stats['n_ticks_candidates'] = int(sum(st['n_ticks'] for _, st in res.values()))
    stats.update(flat_frac=float(1 - nf.mean()), A1_nonflat_delta_lt0=float((dl[nf] < 0).mean()), A1_nonflat_clip_hi=float((dl[nf] > 1).mean()),
                 A1_nonflat_mean=float(np.clip(dl[nf], 0, 1).mean()), A2_clip_hi=float((a2 > 1).mean()), A2_mean=float(np.clip(a2, 0, 1).mean()),
                 abs_inv_lots_pct={q: float(np.percentile(np.abs(inv), q)) for q in (50, 90, 99, 99.9)})
    for ci, c in enumerate(COINS):
        m = r & (D['coin_id'] == ci)
        if m.any():
            stats['per_coin'][c] = dict(n=int(m.sum()), fill=float(D['fill'][m].mean()), rew_mean=float(D['rew'][m].mean()), rew_std=float(D['rew'][m].std()),
                                        inv_abs_med=float(np.median(np.abs(D['inv_lots'][m]))),
                                        nonflat_frac=float((np.abs(D['inv_lots'][m]) >= FLAT_LOTS).mean()),
                                        A2_sat_hi=float((D['a2_raw'][m] > 1).mean()), A2_mean=float(np.clip(D['a2_raw'][m], 0, 1).mean()),
                                        A1_nonflat_lt0=float((D['delta_raw'][m & (np.abs(D['inv_lots']) >= FLAT_LOTS)] < 0).mean()),
                                        A1_nonflat_gt1=float((D['delta_raw'][m & (np.abs(D['inv_lots']) >= FLAT_LOTS)] > 1).mean()))
    json.dump(stats, open(a.out.replace('.npz', '_stats.json'), 'w'), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == '__main__':
    main()
