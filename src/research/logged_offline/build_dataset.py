"""Real logged market-maker dataset (episodes_v2) in Guo's design.  Stores RAW per-decision quantities; the action
scaling, fee scenario and reward clipping are applied at load time (data.py), so ablations need no rebuild.

Timing (episodes_v2): row i = state at tick i (quotes/inventory live AFTER events <= tick i); row i+1 carries the outcome of
the quote held during (i, i+1] (fills, trading_pnl_raw, holding_pnl_raw marked at mid_{i+1}).  Decision i:
  obs_i = [market F(k_i) (27) | slog(inv_i/LOT) | j/T | coin onehot(3)]  (+ 64-d frozen encoder embedding in `emb`),
  quote_i = the live two-sided quote at row i, outcome from row i+1 (same timing as replay.rollout).
Stored quote descriptors: resv_bps = (quote mid - mid)/mid*1e4 (signed), spread_bps = 2*half_spread_bps,
  delta_bps = -sign(inv)*resv_bps for non-flat states (|inv_lots| >= FLAT_LOTS=0.5) and |resv_bps| when flat
  (replay ignores A1 when flat; sign(0)=0).
Only two-sided ticks are decisions.  Consecutive decisions form runs, cut into chunks of --chunk-len ticks; each chunk
ends with an extra observation-only row (next tick's state, reward 0) flagged timeout=1 (truncation, not terminal).
Rows with |inventory| > omega (row i or i+1) are not decisions (they split chunks; counted).  Chunks < MIN_LEN dropped.
Ticks with k < 1800 (feature lookback) are not decisions.  Inventory in episodes_v2 is hour-relative (resets each hour).
"""
import argparse, json, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd

REPO = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(REPO))
from src.research.logged_offline.market import MarketDay, LOT, COINS, MIN_LOOKBACK, N_STATIC, build_obs
from src.research.logged_offline.replay import ReplayCfg

EP = REPO / 'data/processed/episodes_v2'
LABELS = REPO / 'data/processed/market_maker_candidate_labels.csv'
FLAT_LOTS, MIN_LEN = 0.5, 30
OMEGA = 10
NAMES = ['obs', 'terminals', 'timeouts', 'real', 'inv_lots', 'inv1_lots', 'mid0', 'tr_usd', 'ho_usd', 'notional_usd', 'fill',
         'resv_bps', 'spread_bps', 'delta_bps', 'coin_id', 'hour', 'chunk_id', 'addr_id']


import os


def addr_set(variant):
    if variant.startswith('tight'):
        # LO_SELECTION overrides the fold-5 selection file (used by build_fold.py for the other folds)
        t = pd.read_csv(os.environ.get('LO_SELECTION') or REPO / f'experiments/logged_offline/selection/{variant}.csv')
        return set(zip(t.address, t.coin))
    c = pd.read_csv(LABELS)
    if variant == 'curated':
        c = c[(c.profit_tercile == 'top') & (c.lifetime_tercile == 'long')]
    return set(zip(c.address, c.coin))


def process(args):
    date, coin, variant, chunk_len, with_emb = args
    addrs = {a for a, c in addr_set(variant) if c == coin}
    md = MarketDay(coin, date)
    if with_emb: md.load_emb()
    lot = LOT[coin]
    t0 = pd.Timestamp(date) + pd.Timedelta(hours=6)
    aid = {a: i for i, a in enumerate(sorted(addrs))}
    parts = []; stat = dict(n_inv_excluded=0, n_ticks=0, n_two=0, n_chunks=0, n_drop_short=0); cid = 0
    for h in range(24):
        d = pd.read_parquet(EP / f'{date}_{coin}_h{h:02d}_1s.parquet')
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
            dec[-1] = False
            idx = np.flatnonzero(dec)
            if not len(idx): continue
            tr_all = g.trading_pnl_raw.to_numpy(); ho_all = g.holding_pnl_raw.to_numpy()
            nt_all = (np.nan_to_num(g.fill_buy_sz.to_numpy() * g.fill_buy_vwap.to_numpy()) + np.nan_to_num(g.fill_sell_sz.to_numpy() * g.fill_sell_vwap.to_numpy()))
            fl_all = (g.fill_buy_sz.to_numpy() > 0) | (g.fill_sell_sz.to_numpy() > 0)
            resv_all = g.reservation_offset_bps.to_numpy(); half_all = g.half_spread_bps.to_numpy()
            for run in np.split(idx, np.flatnonzero(np.diff(idx) != 1) + 1):
                for c0 in range(0, len(run), chunk_len):
                    ch = run[c0:c0 + chunk_len]
                    if len(ch) < MIN_LEN: stat['n_drop_short'] += 1; continue
                    stat['n_chunks'] += 1; cid += 1
                    rows = np.concatenate([ch, [ch[-1] + 1]]); L = len(ch)
                    obs = build_obs(md.F[k[rows]], inv[rows], 0, coin, T=chunk_len,
                                    extra=md.emb[k[rows]] if with_emb else None)
                    obs[:, N_STATIC + 1] = np.arange(L + 1) / chunk_len
                    ic = inv[ch]; flat = np.abs(ic) < FLAT_LOTS; resv = resv_all[ch]
                    def ext(x, v=0.0): return np.concatenate([np.asarray(x, np.float64), [v]])
                    parts.append(dict(obs=obs.astype(np.float32), terminals=np.zeros(L + 1, np.float32), timeouts=ext(np.zeros(L), 1.0),
                                      real=ext(np.ones(L)), inv_lots=ext(ic), inv1_lots=ext(inv[ch + 1]), mid0=ext(mid[ch], 1.0),
                                      tr_usd=ext(tr_all[ch + 1]), ho_usd=ext(ho_all[ch + 1]), notional_usd=ext(nt_all[ch + 1]),
                                      fill=ext(fl_all[ch + 1].astype(float)), resv_bps=ext(resv), spread_bps=ext(2 * half_all[ch]),
                                      delta_bps=ext(np.where(flat, np.abs(resv), -np.sign(ic) * resv)),
                                      coin_id=np.full(L + 1, COINS.index(coin)), hour=np.full(L + 1, h), chunk_id=np.full(L + 1, cid), addr_id=np.full(L + 1, aid[addr] + 1000 * COINS.index(coin))))
    keys = NAMES
    return (date, coin), ({k: np.concatenate([r[k] for r in parts]) for k in keys} if parts else None), stat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', choices=['curated', 'all', 'tight25', 'tight10'], required=True)
    ap.add_argument('--days', nargs='+', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--chunk-len', type=int, default=300); ap.add_argument('--emb', action='store_true')
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    res = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for key, out, stat in ex.map(process, [(d, c, a.variant, a.chunk_len, a.emb) for d in a.days for c in COINS]):
            print(key, stat, 0 if out is None else len(out['real']), flush=True); res[key] = (out, stat)
    D = {}; off = 0
    for (key, (o, _)) in res.items():
        if o is None: continue
        o['chunk_id'] = o['chunk_id'] + off; off = o['chunk_id'].max() + 1
    for k in NAMES: D[k] = np.concatenate([o[k] for o, _ in res.values() if o is not None])
    obs = D['obs']
    if a.emb:
        D['obs'] = obs[:, :N_STATIC + 5]; D['emb'] = obs[:, N_STATIC + 5:].astype(np.float16)
    D['chunk_len'] = np.array(a.chunk_len)
    np.savez(a.out, **D)
    json.dump(dict(days=a.days, variant=a.variant, chunk_len=a.chunk_len, n_rows=int(len(D['real'])), n_decisions=int(D['real'].sum()),
                   n_chunks=int(D['timeouts'].sum()), n_inv_excluded=int(sum(s['n_inv_excluded'] for _, s in res.values())),
                   n_ticks_candidates=int(sum(s['n_ticks'] for _, s in res.values()))), open(a.out.replace('.npz', '_meta.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
