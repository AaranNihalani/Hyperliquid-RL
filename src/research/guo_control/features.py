"""
Feature / data cache for the Guo-style online-RL control experiment.

Builds, per (coin, day), one .npz under experiments/guo_control/cache/ holding everything the
simulator needs on a 1-second grid aligned to the LOB snapshot file (tick k <-> tick_time[k];
a "day" here is the LOB file's 06:00 UTC -> next-day 06:00 UTC window):

  tick_ns   int64 (T,)   tick times
  bid0,ask0 float (T,)   best bid / ask from the 1s snapshot
  emb       float32 (T,64) frozen Attn-LOB encoder embedding at tick k (window ending at k; NaN
                        where the encoder has no window: first 27 ticks and last HORIZON ticks)
  dyn       float32 (T,24) dynamic market state (see DYN_NAMES): 18 OSI + 3 RV + 3 RSI
  tr_ptr    int64 (T+1,) CSR pointer: trades in bin k = [tick k, tick k+1) are tr_px[tr_ptr[k]:tr_ptr[k+1]]
  tr_px, tr_sz float (N,) real trades (price, base size), tr_side int8 (+1 buy aggressor, -1 sell)

No-lookahead convention: dyn[k] is computed only from events with time < tick_time[k]
(bins 0..k-1), so the observation at tick k never contains data from the interval the agent
is about to be filled in ([k, k+1)).  emb[k] uses snapshots <= k.

Dynamic market state (Guo Sec III-A):
  OSI = (sum V_buy - sum V_sell)/(sum V_buy + sum V_sell), on volume and on order COUNT, for
  3 event categories x windows 10s/60s/300s = 18 features:
    trades           : buy = buy-aggressor trade, sell = sell-aggressor trade (all trades of the coin)
    new limit orders : statusId==open(1), orderType==Limit(0); buy = bid side (isAsk False)
    cancellations    : statusId==canceled(2), orderType==Limit(0); buy = bid-side cancel
  (Deviation: cancels by scheduled-cancel/margin etc. and trigger orders excluded; orders on
   the whole book, not just top levels -- reading is cheap so no subsetting was needed.)
  RV over 5/10/30 min: sqrt(sum of squared 1s log-mid returns), in bps.
  RSI over 5/10/30 min on 1s mid changes: sum(up)/(sum(up)+sum(down)) - 0.5 (in [-0.5,0.5]).
"""
import gzip, json, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
CACHE = REPO / 'experiments/guo_control/cache'
SNAP = REPO / 'data/processed/lob_snapshots_highfreq'
ENC_CKPT = REPO / 'experiments/20260917_085545_lob_encoder_pretrain_paper_zscore_maxnorm/encoder_best.pt'
COINS = ['BTC', 'ETH', 'SOL']
LOT = {'BTC': 0.01, 'ETH': 0.1, 'SOL': 2.0}
OSI_WINS = [10, 60, 300]
RV_WINS = [300, 600, 1800]
DYN_NAMES = ([f'osi_{c}_{m}_{w}s' for c in ('trade', 'limit', 'cancel') for m in ('vol', 'cnt') for w in OSI_WINS]
             + [f'rv_{w//60}m' for w in RV_WINS] + [f'rsi_{w//60}m' for w in RV_WINS])
MIN_LOOKBACK = 1800  # episodes start at tick >= 1800 so the 30-min windows are fully inside the day


def _hour_files(date):
    d0 = pd.Timestamp(date)
    d1 = d0 + pd.Timedelta(days=1)
    return ([(d0.strftime('%Y%m%d'), h) for h in range(5, 24)] + [(d1.strftime('%Y%m%d'), h) for h in range(0, 7)])


def _load_trades_hour(args):
    d, h, t0, t1 = args
    p = REPO / 'data/trades' / d / f'{h}.gz'
    out = {c: [] for c in COINS}
    if not p.exists():
        return out
    keys = {c: f'"coin":"{c}"' for c in COINS}
    with gzip.open(p, 'rt') as f:
        for line in f:
            for c, k in keys.items():
                if k in line[:20]:
                    j = json.loads(line)
                    out[c].append((np.datetime64(j['time'], 'ns').astype('int64'), float(j['px']), float(j['sz']),
                                   1 if j['side'] == 'B' else -1))
                    break
    return out


def _load_orders_hour(args):
    d, h, coin = args
    from src.data.read_data import _read_single_hour
    df = _read_single_hour(REPO / 'data/order_statuses', d, h, coin.lower(), False,
                           ['ts', 'isAsk', 'statusId', 'sz', 'orderTypeId'])
    if df is None:
        return None
    df = df[(df.orderTypeId == 0) & df.statusId.isin([1, 2])]
    return (df.ts.astype('int64').to_numpy(), df.isAsk.to_numpy(), df.statusId.to_numpy(), df.sz.to_numpy(np.float64))


def _bin(ts, t0, T):
    return np.floor((ts - t0) / 1e9).astype(np.int64)


def _side_bins(k, buy, sz, T):
    """per-second (buyvol, sellvol, buycnt, sellcnt) arrays from bin index k."""
    ok = (k >= 0) & (k < T)
    k, buy, sz = k[ok], buy[ok], sz[ok]
    o = np.zeros((4, T))
    o[0] = np.bincount(k[buy], sz[buy], T)
    o[1] = np.bincount(k[~buy], sz[~buy], T)
    o[2] = np.bincount(k[buy], None, T)
    o[3] = np.bincount(k[~buy], None, T)
    return o


def _win_sum(x, w):
    """S[k] = sum x[k-w:k] (bins strictly before tick k)."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    idx = np.arange(len(x))
    return c[idx] - c[np.maximum(idx - w, 0)]


def _osi(b, s):
    den = b + s
    return np.where(den > 0, (b - s) / np.where(den > 0, den, 1), 0.0)


def build_dyn(mid, tr_bins, orders_new, orders_can, T):
    feats = []
    mid = pd.Series(mid).ffill().bfill().to_numpy()  # tick 0 of each day has a NaN book (would poison the cumsums)
    for cat in (tr_bins, orders_new, orders_can):
        for mode in (0, 1):  # vol, count
            b = cat[0 + 2 * mode]; s = cat[1 + 2 * mode]
            for w in OSI_WINS:
                feats.append(_osi(_win_sum(b, w), _win_sum(s, w)))
    ret = np.zeros(T); ret[1:] = np.diff(np.log(mid))
    d = np.zeros(T); d[1:] = np.diff(mid)
    # bins strictly before tick k: return r[j]=log(mid[j]/mid[j-1]) is known at tick j, so use j<=k
    for w in RV_WINS:
        c = np.concatenate([[0.0], np.cumsum(ret ** 2)]); idx = np.arange(T) + 1
        feats.append(np.sqrt(np.maximum(c[idx] - c[np.maximum(idx - w, 0)], 0)) * 1e4)
    up, dn = np.maximum(d, 0), np.maximum(-d, 0)
    for w in RV_WINS:
        cu = np.concatenate([[0.0], np.cumsum(up)]); cd = np.concatenate([[0.0], np.cumsum(dn)]); idx = np.arange(T) + 1
        u = cu[idx] - cu[np.maximum(idx - w, 0)]; dd = cd[idx] - cd[np.maximum(idx - w, 0)]
        feats.append(np.where(u + dd > 0, u / np.where(u + dd > 0, u + dd, 1), 0.5) - 0.5)
    return np.stack(feats, 1).astype(np.float32)


def size_scalers():
    import json as _j
    p = CACHE / 'size_scalers.json'
    if p.exists():
        return {c: tuple(v) for c, v in _j.load(open(p)).items()}
    from src.agents.encoder_bridge import get_size_scaler
    out = {c: tuple(None if x is None else float(x) for x in get_size_scaler(c)) for c in COINS}
    _j.dump(out, open(p, 'w'))
    return out


def build_day(date, workers=6, device='cpu'):
    """Builds and caches all three coins for `date` (YYYY-MM-DD)."""
    if all((CACHE / f'{date}_{c}.npz').exists() for c in COINS):
        return
    import torch
    torch.set_num_threads(8)
    from src.agents.encoder_bridge import load_encoder, per_second_embeddings
    t_start = time.time()
    lob = {c: pd.read_parquet(SNAP / f'{date}_{c}_1000ms.parquet') for c in COINS}
    t0 = lob['BTC'].tick_time.iloc[0].to_datetime64().astype('datetime64[ns]').astype('int64')
    T = len(lob['BTC']); t1 = t0 + T * 10 ** 9
    files = _hour_files(date)
    with ProcessPoolExecutor(workers) as ex:
        tr_parts = list(ex.map(_load_trades_hour, [(d, h, t0, t1) for d, h in files]))
        ord_parts = {c: list(ex.map(_load_orders_hour, [(d, h, c) for d, h in files])) for c in COINS}
    enc = load_encoder(ENC_CKPT, device); sc = size_scalers()
    for c in COINS:
        df = lob[c]
        assert df.tick_time.iloc[0].to_datetime64().astype('datetime64[ns]').astype('int64') == t0 and len(df) == T
        bid0 = df.bid_px_0.to_numpy(np.float64); ask0 = df.ask_px_0.to_numpy(np.float64)
        # repair the (garbage) first-tick book, which the encoder pipeline also trims: forward/back fill from
        # first fully populated row is done by the episode sampler (starts >= 1800), values kept as-is here.
        mid = (bid0 + ask0) / 2
        tr = np.array([x for part in tr_parts for x in part[c]], dtype=np.float64).reshape(-1, 4)
        tr = tr[(tr[:, 0] >= t0) & (tr[:, 0] < t1)]
        tr = tr[np.argsort(tr[:, 0], kind='stable')]
        k = _bin(tr[:, 0], t0, T)
        tr_ptr = np.searchsorted(k, np.arange(T + 1)).astype(np.int64)
        tb = _side_bins(k, tr[:, 3] > 0, tr[:, 2], T)
        parts = [p for p in ord_parts[c] if p is not None]
        ts = np.concatenate([p[0] for p in parts]).astype(np.int64); isask = np.concatenate([p[1] for p in parts])
        st = np.concatenate([p[2] for p in parts]); sz = np.concatenate([p[3] for p in parts])
        kk = _bin(ts, t0, T)
        nw = st == 1; cn = st == 2
        ob = _side_bins(kk[nw], ~isask[nw], sz[nw], T); cb = _side_bins(kk[cn], ~isask[cn], sz[cn], T)
        dyn = build_dyn(mid, tb, ob, cb, T)
        es = per_second_embeddings(enc, date, c, sc[c][0], sc[c][1], size_max=sc[c][2], device=device)
        emb = np.full((T, 64), np.nan, np.float32)
        pos = ((es.index.to_numpy().astype('datetime64[ns]').astype('int64') - t0) // 10 ** 9).astype(int)
        emb[pos] = np.stack(es.to_numpy())
        np.savez(CACHE / f'{date}_{c}.npz', tick_ns=(t0 + np.arange(T) * 10 ** 9), bid0=bid0, ask0=ask0, emb=emb, dyn=dyn,
                 tr_ptr=tr_ptr, tr_px=tr[:, 1], tr_sz=tr[:, 2], tr_side=tr[:, 3].astype(np.int8))
        print(f'[{time.time()-t_start:.0f}s] cached {date} {c}: T={T} trades={len(tr)} '
              f'orders new={nw.sum()} cancel={cn.sum()}', flush=True)


def load_day(date, coin):
    z = np.load(CACHE / f'{date}_{coin}.npz')
    return {k: z[k] for k in z.files}


if __name__ == '__main__':
    for d in sys.argv[1:] or ['2025-12-08', '2025-12-09', '2025-12-10', '2025-12-11']:
        build_day(d)
